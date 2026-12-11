"""Train and evaluate a passage ranker using human-written SQuAD questions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .knowledge import ARTIFACTS, CORPUS, HISTORY, PassageIndex, release_articles, squad_articles, squad_examples


def candidate_groups(articles, training=False):
    passages, questions = squad_examples(articles)
    index = PassageIndex(passages)
    for question, correct in questions:
        rows = index.candidates(question, include=correct if training else None)
        yield correct, [(position, features) for position, features, _ in rows]


def train(articles):
    differences = []
    for correct, group in candidate_groups(articles, training=True):
        positive = next((np.asarray(features) for position, features in group if position == correct), None)
        if positive is not None:
            differences.extend(positive - features for position, features in group if position != correct)
    values = np.asarray(differences, dtype=np.float64)
    scale = np.maximum(values.std(axis=0), 0.01)
    values /= scale
    weights = np.zeros(values.shape[1])
    for _ in range(240):
        margin = np.clip(values @ weights, -40, 40)
        gradient = -values.T @ (1 / (1 + np.exp(margin))) / len(values) + 0.01 * weights
        weights -= 0.35 * gradient
    return weights / scale, len(values)


def evaluate(groups, weights=None):
    ranks = []
    for correct, group in groups:
        if weights is not None:
            group = sorted(group, key=lambda row: np.dot(weights, row[1]), reverse=True)
        rank = next((rank for rank, (position, _) in enumerate(group, 1) if position == correct), 0)
        ranks.append(rank)
    return {
        "questions": len(ranks),
        "top1_accuracy": round(sum(rank == 1 for rank in ranks) / len(ranks), 4),
        "mrr_at_12": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 4),
    }


def article_splits(articles):
    articles = sorted(articles, key=lambda article: article["title"])
    np.random.default_rng(42).shuffle(articles)
    training_end = int(len(articles) * 0.7)
    validation_end = int(len(articles) * 0.85)
    return articles[:training_end], articles[training_end:validation_end], articles[validation_end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CORPUS)
    parser.add_argument("--release-data", type=Path, default=HISTORY)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "knowledge")
    args = parser.parse_args()
    articles = squad_articles(args.source)
    if len(articles) < 10:
        parser.error("Supply at least 10 distinct articles.")
    training, validation_groups, test_groups = article_splits(articles)
    release_groups = release_articles(args.release_data) if args.release_data.is_file() else []
    release_training, release_validation, release_test = article_splits(release_groups) if len(release_groups) >= 4 else ([], [], [])
    weights, comparisons = train(training + release_training)
    validation = list(candidate_groups(validation_groups))
    test = list(candidate_groups(test_groups))
    report = {
        "source": "https://rajpurkar.github.io/SQuAD-explorer/",
        "license": "CC BY-SA 4.0",
        "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "articles": {"train": len(training), "validation": len(validation_groups), "test": len(test_groups)},
        "training_questions": len(squad_examples(training)[1]),
        "training_comparisons": comparisons,
        "validation": {"lexical": evaluate(validation), "trained": evaluate(validation, weights)},
        "test": {"lexical": evaluate(test), "trained": evaluate(test, weights)},
    }
    if release_training:
        release_data = json.loads(args.release_data.read_text(encoding="utf-8"))
        release_validation_cases = list(candidate_groups(release_validation))
        release_test_cases = list(candidate_groups(release_test))
        report["official_2026_releases"] = {
            "collected_at": release_data["collected_at"],
            "sha256": hashlib.sha256(args.release_data.read_bytes()).hexdigest(),
            "total_records": len(release_data["records"]),
            "training_records": sum(len(article["paragraphs"]) for article in release_training),
            "training_questions": len(squad_examples(release_training)[1]),
            "held_out_test_projects": [article["title"] for article in release_test],
            "validation": {"lexical": evaluate(release_validation_cases), "trained": evaluate(release_validation_cases, weights)},
            "test": {"lexical": evaluate(release_test_cases), "trained": evaluate(release_test_cases, weights)},
        }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("ranker", {"weights": weights.tolist()}), ("report", report)):
        target = args.output / (name + ".json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
