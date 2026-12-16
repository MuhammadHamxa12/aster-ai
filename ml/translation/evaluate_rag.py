"""Measure passage recall on held-out articles without indexing their questions."""
import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from .embeddings import ENCODER
from .knowledge import CORPUS, squad_articles, squad_examples
from .train_ranker import article_splits
from .vector_db import build, search


def evaluate(articles, encoder, maximum):
    passages, questions = squad_examples(articles)
    random.Random(7).shuffle(questions)
    ranks = []
    with TemporaryDirectory() as folder:
        path = Path(folder) / "evaluation.sqlite3"
        count = build(path, passages, encoder)
        for question, expected in questions[:maximum]:
            target = passages[expected]
            results = search(path, question, 5)
            ranks.append(next((i for i, row in enumerate(results, 1)
                               if row.url == target.url and row.text in " ".join(target.text.split())), 0))
    return dict(questions=len(ranks), chunks=count, recall_1=ranks.count(1)/len(ranks),
                recall_5=sum(bool(r) for r in ranks)/len(ranks),
                mrr_5=sum(1/r for r in ranks if r)/len(ranks))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--limit", type=int, default=2000)
    cli.add_argument("--encoder", type=Path, default=ENCODER)
    args = cli.parse_args()
    if args.limit < 1 or not args.encoder.is_file():
        cli.error("Train an encoder and use a positive evaluation limit")
    test = article_splits(squad_articles(CORPUS))[2]
    result = evaluate(test, args.encoder, args.limit)
    args.encoder.with_suffix(".hybrid.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
