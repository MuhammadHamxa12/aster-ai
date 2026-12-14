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
    BEGIN, CHECKPOINT, CONTEXT, END, FORMAT_VERSION, VOCABULARY, WIDTH,
    byte_tokens, generate, prompt_tokens,
)
from .train_cpu_demo import CharacterTransformer, average_loss, train
from .train_ranker import article_splits


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")


def language_row(tokens, start=0):
    values = np.asarray(tokens)
    return values[:-1], values[1:], start


def encode_pair(job, answer):
    target = [*byte_tokens(answer), END]
    prompt = prompt_tokens(job, CONTEXT - len(target) + 1)
    return language_row(prompt + target, len(prompt) - 1)


def sampled(items, count, rng):
    order = rng.permutation(len(items))[:count]
    return [items[i] for i in order]


def squad_material(articles):
    passages, pairs = [], []
    for article in articles:
        for paragraph in article["paragraphs"]:
            passage = paragraph["context"]
            tokens = byte_tokens(passage)
            if tokens:
                passages.append(language_row([BEGIN, *tokens[:CONTEXT - 1], END]))
            reference = ((article["title"], "", passage),)
            for qa in paragraph["qas"]:
                if not qa.get("answers"):
                    continue
                answer = qa["answers"][0]["text"].strip()
                job = WritingRequest(qa["question"], references=reference)
                available = CONTEXT - len(byte_tokens(answer)) - len(byte_tokens(job.text)) - 5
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
    for line in (args.examples / "scratch_chat.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            job = WritingRequest.from_mapping(row)
            if normalized(job.text) in held_out:
                raise ValueError("A custom training prompt also appears in a held-out split.")
            writing["train"].append((job, message_text(row["response"], "response")))

    lm_rows, qa_rows, release_rows = {}, {}, {}
    for name in SPLITS:
        passages, pairs = squad_material(article_groups[name])
        if not passages or not pairs:
            raise ValueError(f"Not enough SQuAD source content in the {name} split.")
        lm_rows[name] = sampled(passages, args.rows if name == "train" else 96, rng)
        qa_rows[name] = sampled(pairs, args.rows if name == "train" else 64, rng)
        if releases:
            _, release_rows[name] = squad_material(releases[name])
        else:
            release_rows[name] = []
    return lm_rows, qa_rows, release_rows, writing


def summarize_evaluation(model, cases):
    if not cases:
        return None
    exact_matches = 0
    for job, reference in cases:
        prediction = generate(model, prompt_tokens(job, CONTEXT - 96))
        exact_matches += normalized(prediction) == normalized(reference)
    return {"rows": len(cases), "exact_matches": exact_matches}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def print_epoch(metrics):
    print(f"Epoch {metrics['epoch']}: validation loss {metrics['validation_loss']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad", type=Path, default=CORPUS)
    parser.add_argument("--releases", type=Path, help=f"Optional verified release snapshot, such as {HISTORY}")
    parser.add_argument("--examples", type=Path, default=ROOT / "examples")
    parser.add_argument("--output", type=Path, default=CHECKPOINT.parent)
    parser.add_argument("--rows", type=int, default=384)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.rows, args.pretrain_epochs, args.epochs) < 1 or not 0 < args.learning_rate <= 1:
        parser.error("Row and epoch counts must be positive and learning rate must be in (0, 1].")
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new directory for each training run.")

    rng = np.random.default_rng(args.seed)
    lm_rows, qa, releases, writing = grouped_data(args, rng)
    model = CharacterTransformer(VOCABULARY, CONTEXT, rng, width=WIDTH)
    initial = average_loss(model, lm_rows["validation"])
    print(f"Pretraining from random weights. Initial validation loss {initial:.4f}", flush=True)
    lm_metrics, lm_epoch = train(model, lm_rows, args.pretrain_epochs, rng, progress=print_epoch)
    lm_test_loss = average_loss(model, lm_rows["test"])

    rows = {}
    for name in SPLITS:
        repeats = max(1, len(qa[name]) // len(writing[name]))
        rows[name] = [encode_pair(*pair) for pair in qa[name] + releases[name] + writing[name] * repeats]
    print("Supervised instruction training", flush=True)
    instruction_initial = average_loss(model, rows["validation"])
    metrics, best = train(model, rows, args.epochs, rng, learning_rate=args.learning_rate, progress=print_epoch)
    report = {
        "initialization": "random", "seed": args.seed, "device": "cpu",
        "python": sys.version.split()[0], "numpy": np.__version__,
        "parameters": sum(value.size for value in model.weights.values()),
        "context_tokens": CONTEXT,
        "training_settings": {"pretrain_learning_rate": 0.003, "instruction_learning_rate": args.learning_rate},
        "sources": {
            "squad_sha256": digest(args.squad),
            "verified_releases_sha256": digest(args.releases) if args.releases else None,
            "examples_sha256": {file.name: digest(file) for file in sorted(args.examples.glob("*.jsonl"))},
        },
        "rows": {name: {"raw_passages": len(lm_rows[name]), "squad": len(qa[name]),
                        "release_questions": len(releases[name]), "writing": len(writing[name]),
                        "instruction_rows_with_repeated_writing_examples": len(rows[name])} for name in SPLITS},
        "pretraining": {"initial_validation_loss": initial, "epochs": lm_metrics, "best_epoch": lm_epoch,
                        "test_loss_at_best_epoch": lm_test_loss},
        "instruction_training": {"initial_validation_loss": instruction_initial, "epochs": metrics,
                                 "best_epoch": best, "test_loss": average_loss(model, rows["test"])},
        "held_out_exact_match": {
            "writing": summarize_evaluation(model, writing["test"]),
            "squad": summarize_evaluation(model, qa["test"]),
            "verified_releases": summarize_evaluation(model, releases["test"]),
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "weights.npz", format_version=FORMAT_VERSION, **model.weights)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {report['parameters']:,} trained parameters to {args.output}.")


if __name__ == "__main__":
    main()
