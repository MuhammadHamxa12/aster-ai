"""Fit a shared neural query/passage encoder with in-batch negatives."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .embeddings import ENCODER, ids, initial
from .knowledge import ARTIFACTS, CORPUS, squad_articles, squad_examples
from .train_ranker import article_splits

TRAIN = ARTIFACTS / "squad-train-v1.1.json"


def examples(articles):
    passages, questions = squad_examples(articles)
    docs = [ids(row.title + " " + row.text) for row in passages]
    pairs = [(ids(text), i) for text, i in questions if docs[i]]
    return docs, [(q, i) for q, i in pairs if q]


def encode(model, rows):
    device = model.weight.device
    lengths = torch.tensor([len(row) for row in rows], device=device)
    offset = lengths.cumsum(0) - lengths
    values = torch.tensor([v for row in rows for v in row], dtype=torch.long, device=device)
    return F.normalize(model(values, offset), dim=1)


@torch.no_grad()
def evaluate(model, data):
    docs, pairs = data
    if not pairs:
        raise ValueError("Missing evaluation questions")
    matrix = torch.cat([encode(model, docs[i:i+64]) for i in range(0, len(docs), 64)])
    hits = []
    for i in range(0, len(pairs), 64):
        queries, correct = zip(*pairs[i:i+64])
        top = (encode(model, queries) @ matrix.T).topk(min(5, len(docs))).indices.tolist()
        hits.extend(row.index(target)+1 if target in row else 0 for target, row in zip(correct, top))
    return dict(questions=len(hits), passages=len(docs), recall_1=hits.count(1)/len(hits),
                recall_5=sum(bool(h) for h in hits)/len(hits),
                mrr_5=sum(1/h for h in hits if h)/len(hits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=TRAIN)
    parser.add_argument("--output", type=Path, default=ENCODER)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Provide a positive epoch count")
    torch.set_num_threads(2)
    torch.manual_seed(7)
    rng = random.Random(7)
    train, validation, test = article_splits(squad_articles(CORPUS))
    if args.source.is_file() and args.source.resolve() != CORPUS.resolve():
        excluded = {row["title"] for row in validation + test}
        train = [row for row in squad_articles(args.source) if row["title"] not in excluded]
    docs, pairs = examples(train)
    valid = examples(validation)
    model = torch.nn.EmbeddingBag.from_pretrained(torch.from_numpy(initial()), freeze=False,
                                                 mode="sum", sparse=True).to(args.device)
    opt = torch.optim.SparseAdam(model.parameters(), lr=.008)
    best = evaluate(model, valid)
    report = dict(parameters=model.weight.numel(), device=args.device, train_questions=len(pairs),
                  train_passages=len(docs), initial=best, epochs=[], selected_epoch=0)
    print(report, flush=True)
    weights = model.weight.detach().cpu().clone()
    for epoch in range(args.epochs):
        rng.shuffle(pairs)
        for start in range(0, len(pairs), 96):
            batch = {i:q for q, i in pairs[start:start+96]}
            if len(batch) < 2:
                continue
            query = encode(model, list(batch.values()))
            passage = encode(model, [docs[i] for i in batch])
            scores = query @ passage.T / .05
            target = torch.arange(len(batch), device=scores.device)
            loss = (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid contrastive loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
        result = evaluate(model, valid)
        report["epochs"].append(result)
        print(epoch+1, result, flush=True)
        if result["mrr_5"] > best["mrr_5"]:
            best = result
            report["selected_epoch"] = epoch+1
            weights = model.weight.detach().cpu().clone()
    with torch.no_grad():
        model.weight.copy_(weights)
    report["test"] = evaluate(model, examples(test))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".npy.tmp")
    with temp.open("wb") as stream:
        np.save(stream, weights.numpy(), allow_pickle=False)
    temp.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
