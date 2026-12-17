"""Assemble reviewed examples, SQuAD and optional OPUS-100 parallel training rows."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from ..data import load_splits
from ..knowledge import ARTIFACTS, squad_articles
from ..vector_db import TRAIN
from .corpus import ROOT, audit_splits, fingerprint

LANGUAGES = {"en": "English", "ur": "Urdu", "fr": "French", "ar": "Arabic"}


def parallel(path, pair, download):
    url = ("https://datasets-server.huggingface.co/rows?dataset=Helsinki-NLP%2Fopus-100&config="
           + pair + "&split=train&offset=0&length=100")
    if not path.exists() and download:
        with urlopen(Request(url, headers={"User-Agent": "Aster-Lab/1"}), timeout=30) as response:
            data = response.read(2_000_001)
        if len(data) > 2_000_000 or not json.loads(data)["rows"]:
            raise ValueError("Invalid parallel corpus response")
        path.write_bytes(data)
    for record in json.loads(path.read_bytes())["rows"]:
        item = record["row"]["translation"]
        a, b = pair.split("-")
        if record["row_idx"] % 2:
            a, b = b, a
        source, target = item[a].strip(), item[b].strip()
        if min(len(source), len(target)) < 3 or max(len(source), len(target)) > 140:
            continue
        if any(flag in source+target for flag in ("@", "://", "<", ">")):
            continue
        yield dict(text=source, translation=target, source_language=LANGUAGES[a], target_language=LANGUAGES[b])


def qa_rows(source, maximum):
    if not maximum:
        return
    articles = squad_articles(source)
    rng = random.Random(7)
    rng.shuffle(articles)
    count = 0
    # Round-robin articles for coverage even with a small budget.
    pools = []
    for article in articles:
        rows = [(p["context"], q) for p in article["paragraphs"] for q in p["qas"] if q["answers"]]
        rng.shuffle(rows)
        pools.append(rows)
    while any(pools):
        for pool in pools:
            if not pool:
                continue
            context, q = pool.pop()
            response = q["answers"][0]["text"].strip()
            if len(context) > 580 or len(q["question"]) > 160 or not response or response not in context:
                continue
            yield {"message": "Answer from the passage.\n" + context + "\n" + q["question"], "response": response}
            count += 1
            if count >= maximum:
                return


def prepare(output, examples, source, maximum, pairs, download):
    splits = load_splits(examples)
    output.mkdir(parents=True, exist_ok=False)
    for name in (*splits, "scratch_chat"):
        shutil.copyfile(examples / (name + ".jsonl"), output / (name + ".jsonl"))
    used = {fingerprint(value) for rows in splits.values() for row in rows for value in row.split_texts()}
    for line in (output / "scratch_chat.jsonl").read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        used.update((fingerprint(row["message"]), fingerprint(row["response"])))
    counts = {}
    files = {}
    if maximum:
        files["squad"] = source
    streams = [("squad", qa_rows(source, maximum))]
    for pair in pairs:
        file = ARTIFACTS / f"opus-{pair}.json"
        files[pair] = file
        streams.append((pair, parallel(file, pair, download)))
    for group, rows in streams:
        target = output / ("scratch_chat.jsonl" if group == "squad" else "train.jsonl")
        counts[group] = 0
        with target.open("a", encoding="utf-8") as stream:
            stream.write("\n")
            for row in rows:
                a, b = (row["message"], row["response"]) if group == "squad" else (row["text"], row["translation"])
                keys = {fingerprint(a), fingerprint(b)}
                if len(keys) != 2 or keys & used:
                    continue
                used.update(keys)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[group] += 1
    load_splits(output)
    audit_splits(output, True)
    details = dict(added=counts, sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()})
    (output / "manifest.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qa", type=int, default=256)
    parser.add_argument("--source", type=Path, default=TRAIN)
    parser.add_argument("--opus", nargs="+", choices=["en-ur", "en-fr", "ar-en"], default=[])
    parser.add_argument("--download", action="store_true", help="Fetch missing OPUS samples from Hugging Face")
    args = parser.parse_args()
    if args.qa < 0:
        parser.error("Use a nonnegative QA limit")
    prepare(args.output, ROOT / "examples", args.source, args.qa, args.opus, args.download)


if __name__ == "__main__":
    main()
