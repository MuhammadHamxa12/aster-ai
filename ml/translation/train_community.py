"""Evaluate a dated ranker update and promote it only on validation evidence."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from .collect_community import COMMUNITY
from .freshness import write_artifact
from .knowledge import CORPUS, RANKER, squad_articles
from .train_ranker import article_splits, candidate_groups, evaluate, train


def community_splits(records):
    tags = defaultdict(list)
    for record in records:
        tags[record["tag"]].append(record)
    splits = [[], [], []]
    rng = np.random.default_rng(2026)
    for name, group in sorted(tags.items()):
        group.sort(key=lambda record: record["answer_url"])
        rng.shuffle(group)
        size = len(group)
        train_end = max(1, int(size * 0.65))
        validation_end = max(train_end + 1, int(size * 0.82))
        for split, items in zip(splits, (group[:train_end], group[train_end:validation_end], group[validation_end:])):
            if items:
                split.append({
                    "title": name,
                    "paragraphs": [
                        {"context": row["answer"], "source_url": row["answer_url"],
                         "qas": [{"question": row["question"], "answers": [True]}]}
                        for row in items
                    ],
                })
    return splits


def main():
    public = json.loads(COMMUNITY.read_text(encoding="utf-8"))
    training, validation, test = community_splits(public["records"])
    fresh, comparisons = train(training)
    previous = np.array(json.loads(RANKER.read_text(encoding="utf-8"))["weights"])
    fresh *= np.linalg.norm(previous) / max(np.linalg.norm(fresh), 1e-9)
    community_validation = list(candidate_groups(validation))
    community_test = list(candidate_groups(test))
    _, squad_validation_articles, squad_test_articles = article_splits(squad_articles(CORPUS))
    squad_validation = list(candidate_groups(squad_validation_articles))
    squad_test = list(candidate_groups(squad_test_articles))
    baseline = evaluate(squad_validation, previous)
    selected, fraction = previous, 0.0
    best = evaluate(community_validation, previous)["mrr_at_12"]
    for candidate_fraction in (0.15, 0.3, 0.5, 0.75, 1):
        candidate = (1 - candidate_fraction) * previous + candidate_fraction * fresh
        general = evaluate(squad_validation, candidate)
        score = evaluate(community_validation, candidate)["mrr_at_12"]
        if general["mrr_at_12"] >= baseline["mrr_at_12"] - 0.002 and score > best:
            selected, fraction, best = candidate, candidate_fraction, score

    def compare(rows):
        return {"previous": evaluate(rows, previous), "candidate": evaluate(rows, fresh), "deployed": evaluate(rows, selected)}

    report = {
        "source": "https://stackoverflow.com/",
        "license": public["license"],
        "collected_at": public["collected_at"],
        "dataset_sha256": hashlib.sha256(COMMUNITY.read_bytes()).hexdigest(),
        "total_accepted_answers": len(public["records"]),
        "latest_answer_published_at": max(row["published_at"] for row in public["records"]),
        "training_questions": sum(len(article["paragraphs"]) for article in training),
        "training_comparisons": comparisons,
        "deployed_community_weight": fraction,
        "community_validation": compare(community_validation),
        "community_test": compare(community_test),
        "squad_test": compare(squad_test),
    }
    write_artifact(RANKER.with_name("community-candidate.json"), {"weights": fresh.tolist()})
    write_artifact(RANKER.with_name("community-report.json"), report)
    if fraction:
        write_artifact(RANKER, {"weights": selected.tolist()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
