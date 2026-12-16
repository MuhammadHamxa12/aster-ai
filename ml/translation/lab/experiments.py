"""Run the educational exercises on a saved, local causal checkpoint."""
import argparse
import json
from math import comb
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from ..train import batch_examples
from .basics import capitals, maths
from .corpus import ROOT, build_data, chunks, tokenizer_comparison
from .feedback import experiment, trl_dpo
from .models import decoding, distill, objectives, step
from .systems import systems_checks
from .training import adapt


def pass_at_k(total, correct, k):
    if not 0 <= correct <= total or not 1 <= k <= total:
        raise ValueError("Invalid pass@k counts")
    return 1 - comb(total-correct, k) / comb(total, k)


def rouge_l(prediction, reference):
    """Whitespace tokenization keeps non-Latin words for multilingual ROUGE-L."""
    a, b = prediction.casefold().split(), reference.casefold().split()
    previous = [0] * (len(b)+1)
    for token in a:
        row = [0]
        for i, other in enumerate(b):
            row.append(previous[i]+1 if token == other else max(row[-1], previous[i+1]))
        previous = row
    return 2*previous[-1]/max(1, len(a)+len(b))


@torch.no_grad()
def overlap(model, tokenizer, rows):
    groups = {}
    for row in rows:
        ids = tokenizer.apply_chat_template(row["messages"], add_generation_prompt=True, return_tensors="pt")
        length = ids.shape[1]
        budget = min(48, model.config.max_position_embeddings-length)
        if budget <= 0:
            raise ValueError("Prompt exceeds model context")
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=budget,
                                do_sample=False, use_cache=True)
        prediction = tokenizer.decode(result[0, length:], skip_special_tokens=True)
        groups.setdefault(row["group"], []).append((prediction, row["response"]))
    report = {}
    for group, pairs in groups.items():
        pred, ref = zip(*pairs)
        report[group] = dict(count=len(pairs), exact=sum(a==b for a,b in pairs)/len(pairs),
                             bleu=BLEU(effective_order=True).corpus_score(pred, [ref]).score,
                             rouge_l=sum(rouge_l(a,b) for a,b in pairs)/len(pairs))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--trl", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    set_seed(7)
    torch.set_num_threads(2)
    report = {}

    def record(name, value):
        report[name] = value
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(name, value, flush=True)

    record("maths", maths())
    record("tiny", capitals())
    record("expanded", capitals(True))
    record("systems", systems_checks())
    splits, texts = build_data(ROOT / "examples")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    record("tokenizers", tokenizer_comparison(texts))
    record("objectives", objectives(tok, texts, args.output))
    batch = batch_examples(chunks(tok, texts, 48)[:2], tok.pad_token_id)
    for mode in ("prefix", "prompt"):
        tuned = adapt(AutoModelForCausalLM.from_pretrained(args.model), mode)
        record(mode, step(tuned, **batch))
        tuned.save_pretrained(args.output / mode)
    student, loss = distill(model, batch)
    student.save_pretrained(args.output / "student")
    tok.save_pretrained(args.output / "student")
    record("distillation_kl", loss)
    record("decoding", decoding(model, tok, "Pakistan ka capital"))
    record("validation", overlap(model, tok, splits["validation"]))
    record("intent", experiment(model, tok, args.output))
    if args.trl:
        record("trl_dpo", trl_dpo(model, tok, args.output / "trl"))


if __name__ == "__main__":
    main()
