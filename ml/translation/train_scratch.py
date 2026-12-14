"""Train Aster from random weights with local text and instruction examples."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .data import load_splits, normalized
from .knowledge import CORPUS, HISTORY, release_articles, squad_articles
from .prompt import WritingRequest, message_text
from .scratch_model import (
    BEGIN, CHECKPOINT, CONTEXT, END, FORMAT_VERSION, MAX_CONTEXT, REPLY_RESERVE, VOCABULARY, WIDTH,
    byte_tokens, generate, load_checkpoint, prompt_tokens,
)
from .train_cpu_demo import CharacterTransformer, average_loss, train
from .train_ranker import article_splits


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")


def language_row(tokens, start=0):
    values = np.asarray(tokens)
    return values[:-1], values[1:], start


def encode_pair(job, answer, context):
    target = [*byte_tokens(answer), END]
    prompt = prompt_tokens(job, context - len(target) + 1)
    return language_row(prompt + target, len(prompt) - 1)


def sampled(items, count, rng):
    order = rng.permutation(len(items))[:count]
    return [items[i] for i in order]


def squad_material(articles, context):
    passages, pairs = [], []
    for article in articles:
        for paragraph in article["paragraphs"]:
            passage = paragraph["context"]
            tokens = byte_tokens(passage)
            if tokens:
                passages.append(language_row([BEGIN, *tokens[:context - 1], END]))
            reference = ((article["title"], "", passage),)
            for qa in paragraph["qas"]:
                if not qa.get("answers"):
                    continue
                answer = qa["answers"][0]["text"].strip()
                job = WritingRequest(qa["question"], references=reference)
                available = context - len(byte_tokens(answer)) - len(byte_tokens(job.text)) - 5
                if answer and available > 0 and answer.encode("utf-8") in passage.encode("utf-8")[:available]:
                    pairs.append((job, answer))
    return passages, pairs


def grouped_data(args, rng):
    article_groups = dict(zip(SPLITS, article_splits(squad_articles(args.squad))))
    releases = dict(zip(SPLITS, article_splits(release_articles(args.releases)))) if args.releases else {}
    writing = {
        name: [(case.writing_request(auto_source=True), case.reference) for case in cases]
        for name, cases in load_splits(args.examples).items()
    }
    held_out = {normalized(job.text) for name in ("validation", "test") for job, _ in writing[name]}
    training_prompts = {normalized(job.text) for job, _ in writing["train"]}
    for path in (args.examples / "scratch_chat.jsonl", *args.reviewed):
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                job = WritingRequest.from_mapping(row)
                key = normalized(job.text)
                if key in held_out or key in training_prompts:
                    raise ValueError("Prompt duplicates an existing training or held-out example.")
                answer = message_text(row.get("response"), "response")
                encode_pair(job, answer, args.context)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            training_prompts.add(key)
            writing["train"].append((job, answer))

    lm_rows, qa_rows, release_rows = {}, {}, {}
    for name in SPLITS:
        passages, pairs = squad_material(article_groups[name], args.context)
        if not passages or not pairs:
            raise ValueError(f"Not enough SQuAD source content in the {name} split.")
        lm_rows[name] = sampled(passages, args.rows if name == "train" else 96, rng)
        qa_rows[name] = sampled(pairs, args.rows if name == "train" else 64, rng)
        if releases:
            _, release_rows[name] = squad_material(releases[name], args.context)
            if name == "train" and args.release_training_rows is not None:
                release_rows[name] = sampled(release_rows[name], args.release_training_rows, rng)
        else:
            release_rows[name] = []
    return lm_rows, qa_rows, release_rows, writing


def summarize_evaluation(model, cases):
    if not cases:
        return None
    exact_matches = 0
    answered = 0
    over_context = 0
    budget = len(model.weights["position"]) - REPLY_RESERVE
    for job, reference in cases:
        try:
            tokens = prompt_tokens(job, budget)
        except ValueError:
            over_context += 1
            continue
        prediction = generate(model, tokens)
        answered += bool(prediction)
        exact_matches += normalized(prediction) == normalized(reference)
    return {"rows": len(cases), "answered": answered, "over_context": over_context, "exact_matches": exact_matches}


def held_out_results(model, writing, qa, releases):
    return {name: summarize_evaluation(model, cases["test"]) for name, cases in (
        ("writing", writing), ("squad", qa), ("verified_releases", releases),
    )}


def compare_held_out(parent, candidate):
    comparisons = {}
    for name, before in parent.items():
        if before is None:
            continue
        after = candidate[name]
        comparisons[name] = {
            "exact_match_change": after["exact_matches"] - before["exact_matches"],
            "answered_without_exact_match_change": (
                after["answered"] - after["exact_matches"] - before["answered"] + before["exact_matches"]
            ),
        }
    improved = any(change["exact_match_change"] > 0 for change in comparisons.values())
    no_regression = all(
        change["exact_match_change"] >= 0 and change["answered_without_exact_match_change"] <= 0
        for change in comparisons.values()
    )
    return {"eligible_for_review": improved and no_regression, "changes": comparisons}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def print_epoch(metrics):
    print(f"Epoch {metrics['epoch']}: validation loss {metrics['validation_loss']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad", type=Path, default=CORPUS)
    parser.add_argument("--releases", type=Path, help=f"Optional verified release snapshot, such as {HISTORY}")
    parser.add_argument("--release-training-rows", type=int, help="Cap release training examples while retaining held-out release evaluation.")
    parser.add_argument("--examples", type=Path, default=ROOT / "examples")
    parser.add_argument("--output", type=Path, default=CHECKPOINT.parent)
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--from-checkpoint", type=Path)
    parser.add_argument("--reviewed", type=Path, action="append", default=[], help="Reviewed chat JSONL to include in training.")
    parser.add_argument("--rows", type=int, default=384)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.rows, args.epochs) < 1 or args.pretrain_epochs < 0 or not 0 < args.learning_rate <= 1:
        parser.error("Rows and instruction epochs must be positive, pretraining epochs nonnegative, and learning rate in (0, 1].")
    if not CONTEXT <= args.context <= MAX_CONTEXT:
        parser.error(f"--context must be between {CONTEXT} and {MAX_CONTEXT}.")
    if args.release_training_rows is not None and args.release_training_rows < 0:
        parser.error("--release-training-rows cannot be negative.")
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new directory for each training run.")

    rng = np.random.default_rng(args.seed)
    lm_rows, qa, releases, writing = grouped_data(args, rng)
    model = CharacterTransformer(VOCABULARY, args.context, rng, width=WIDTH)
    baseline = load_checkpoint(args.from_checkpoint) if args.from_checkpoint else None
    baseline_evaluation = None
    if baseline is not None:
        old_context = len(baseline.weights["position"])
        if old_context > args.context:
            parser.error("--context cannot shrink a resumed checkpoint.")
        baseline_evaluation = held_out_results(baseline, writing, qa, releases)
        for name, value in baseline.weights.items():
            model.weights[name][:len(value)] = value
    initial = average_loss(model, lm_rows["validation"])
    print(f"Initial validation loss {initial:.4f}", flush=True)
    lm_metrics, lm_epoch = [], None
    lm_test_loss = None
    if args.pretrain_epochs:
        lm_metrics, lm_epoch = train(model, lm_rows, args.pretrain_epochs, rng, progress=print_epoch)
        lm_test_loss = average_loss(model, lm_rows["test"])

    rows = {}
    for name in SPLITS:
        repeats = max(1, len(qa[name]) // len(writing[name]))
        rows[name] = [encode_pair(*pair, args.context) for pair in qa[name] + releases[name] + writing[name] * repeats]
    print("Supervised instruction training", flush=True)
    instruction_initial = average_loss(model, rows["validation"])
    metrics, best = train(model, rows, args.epochs, rng, learning_rate=args.learning_rate, progress=print_epoch)
    candidate_evaluation = held_out_results(model, writing, qa, releases)
    report = {
        "initialization": "own_checkpoint" if baseline is not None else "random", "seed": args.seed, "device": "cpu",
        "python": sys.version.split()[0], "numpy": np.__version__,
        "parameters": sum(value.size for value in model.weights.values()),
        "context_tokens": args.context,
        "training_settings": {"pretrain_learning_rate": 0.003, "instruction_learning_rate": args.learning_rate},
        "sources": {
            "squad_sha256": digest(args.squad),
            "verified_releases_sha256": digest(args.releases) if args.releases else None,
            "examples_sha256": {name: digest(args.examples / name) for name in (
                "train.jsonl", "validation.jsonl", "test.jsonl", "scratch_chat.jsonl",
            )},
            "reviewed_sha256": [{"file": file.name, "sha256": digest(file)} for file in args.reviewed],
            "parent_checkpoint_sha256": digest(args.from_checkpoint) if baseline is not None else None,
        },
        "rows": {name: {"raw_passages": len(lm_rows[name]), "squad": len(qa[name]),
                        "release_questions": len(releases[name]), "writing": len(writing[name]),
                        "instruction_rows_with_repeated_writing_examples": len(rows[name])} for name in SPLITS},
        "pretraining": {"initial_validation_loss": initial, "epochs": lm_metrics, "best_epoch": lm_epoch,
                        "test_loss_at_best_epoch": lm_test_loss},
        "instruction_training": {"initial_validation_loss": instruction_initial, "epochs": metrics,
                                 "best_epoch": best, "test_loss": average_loss(model, rows["test"])},
        "held_out_exact_match": candidate_evaluation,
        "parent_held_out_exact_match": baseline_evaluation,
        "candidate_comparison": compare_held_out(baseline_evaluation, candidate_evaluation) if baseline is not None else None,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "weights.npz", format_version=FORMAT_VERSION, **model.weights)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {report['parameters']:,} trained parameters to {args.output}.")


if __name__ == "__main__":
    main()
