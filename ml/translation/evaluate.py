"""Score a Qwen writing assistant on held-out JSONL with per-task chrF++."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .data import read_examples
from .prompt import HF_MODEL
from .runtime import ModelError, TransformersRuntime


def evaluate(runtime, examples):
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=2)
    by_direction = defaultdict(list)
    by_task = defaultdict(list)
    predictions = []
    for example in examples:
        job = example.writing_request(auto_source=True)
        prediction = runtime.translate(job)
        pair = (prediction, example.reference)
        by_task[example.task].append(pair)
        if example.direction:
            by_direction[example.direction].append(pair)
        predictions.append({
            "task": example.task,
            "direction": example.direction,
            "message": job.text,
            "history": job.history,
            "reference": example.reference,
            "prediction": prediction,
        })
    def scores(groups):
        results = {}
        for label, rows in sorted(groups.items()):
            hypotheses, references = zip(*rows)
            results[label] = {
                "count": len(rows),
                "chrf_pp": round(metric.corpus_score(hypotheses, [references]).score, 2),
            }
        return results

    task_scores = scores(by_task)
    return {
        "model": runtime.model_id,
        "adapter": str(runtime.adapter) if runtime.adapter else None,
        "load_in_4bit": runtime.load_in_4bit,
        "metric": str(metric.get_signature()),
        "tasks": task_scores,
        "directions": scores(by_direction),
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=HF_MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Evaluation report already exists at {args.output}")
        examples = read_examples(args.data)
        runtime = TransformersRuntime(args.model, args.adapter, args.load_in_4bit)
        report = evaluate(runtime, examples)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(f"Wrote scores and predictions for {len(examples)} examples to {args.output}")
    except (OSError, ValueError, ModelError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
