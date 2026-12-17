"""Train an optional LoRA adapter on reviewed or synthetic response preferences."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from ..data import load_splits, normalized
from ..train import batch_examples
from .corpus import ROOT, encode_chat, fingerprint
from .training import adapt


def pairs(path=None):
    groups = {"train": [], "validation": []}
    if path is None:
        # Deterministic mismatches for exercising the pipeline, not human feedback.
        for key, rows in load_splits(ROOT / "examples").items():
            if key in groups:
                for i, row in enumerate(rows):
                    groups[key].append((row.writing_request(auto_source=True).messages(), row.reference,
                                        rows[(i+1) % len(rows)].reference))
    else:
        from ..prompt import WritingRequest, message_text

        seen = set()
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") not in groups or row.get("reviewed") is not True:
                raise ValueError("Provide a split and explicitly reviewed pairs")
            job = WritingRequest.from_mapping(row)
            chosen, rejected = [message_text(row.get(key), key) for key in ("chosen", "rejected")]
            key = fingerprint(job.text)
            if normalized(chosen) == normalized(rejected) or key in seen:
                raise ValueError("Duplicate prompt or indistinguishable answers")
            seen.add(key)
            groups[row["split"]].append((job.messages(), chosen, rejected))
    if not all(groups.values()):
        raise ValueError("Provide both training and validation preferences")
    return groups


def margin(model, batch):
    """Sum assistant log probabilities. Rows alternate chosen and rejected."""
    labels = batch["labels"][:, 1:]
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   use_cache=False).logits[:, :-1].float()
    token_losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    score = -token_losses.sum(dim=1)
    return score[::2] - score[1::2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, help="Local JSONL with explicit approval and splits")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use positive epochs and a fresh output folder")
    set_seed(7)
    torch.set_num_threads(2)
    samples = pairs(args.reviewed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True)
    policy = adapt(base, "lora").to(args.device).eval()
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=.0002)

    def batch(pair):
        messages, chosen, rejected = pair
        rows = [encode_chat(tokenizer, dict(messages=messages, response=value),
                            base.config.max_position_embeddings) for value in (chosen, rejected)]
        return {k:v.to(args.device) for k,v in batch_examples(rows, tokenizer.pad_token_id).items()}

    with torch.no_grad():
        refs = {key: [margin(policy, batch(pair)) for pair in group] for key, group in samples.items()}

    @torch.no_grad()
    def evaluate():
        delta = torch.cat([margin(policy, batch(row)) for row in samples["validation"]])
        loss = -F.logsigmoid(.1 * (delta - torch.cat(refs["validation"]))).mean()
        return dict(preferred=int((delta > 0).sum()), count=len(delta), dpo_loss=float(loss))

    report = dict(source="reviewed" if args.reviewed else "synthetic mismatches",
                  training_pairs=len(samples["train"]), before=evaluate())
    for _ in range(args.epochs):
        for row, ref in zip(samples["train"], refs["train"]):
            opt.zero_grad()
            loss = -F.logsigmoid(.1*(margin(policy, batch(row)) - ref)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            opt.step()
    report["after"] = evaluate()
    if not math.isfinite(report["after"]["dpo_loss"]):
        raise ValueError("Non-finite validation loss")
    policy.save_pretrained(args.output)
    (args.output / "preferences.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
