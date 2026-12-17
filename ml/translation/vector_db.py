"""Local hybrid retrieval. Build a snapshot offline and open it read-only in Django."""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from .embeddings import BUCKETS, DIM, ENCODER, embed, initial, words
from .knowledge import ARTIFACTS, CORPUS, Passage, reference_notes, squad_articles, squad_examples

DATABASE = ARTIFACTS / "knowledge" / "passages.sqlite3"
TRAIN = ARTIFACTS / "squad-train-v1.1.json"


def database_path():
    return Path(os.environ.get("ASTER_VECTOR_DB") or DATABASE)


def connect(path, readonly=False):
    import sqlite_vec

    address = path.resolve().as_uri() + "?mode=ro" if readonly else str(path)
    db = sqlite3.connect(address, uri=readonly)
    try:
        db.enable_load_extension(True)
        try:
            sqlite_vec.load(db)
        finally:
            db.enable_load_extension(False)
        return db
    except Exception:
        db.close()
        raise


def documents(extra=(), corpora=(CORPUS, TRAIN)):
    yield from reference_notes()
    for file in corpora:
        if file.is_file():
            yield from squad_examples(squad_articles(file))[0]
    for file in extra:
        with file.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    data = json.loads(line)
                    yield Passage(data["title"], data["text"], data["url"], data.get("aliases", ""),
                                  roman_urdu=data.get("roman_urdu", ""))


def chunks(passage):
    if not all(isinstance(value, str) and value.strip() for value in (passage.title, passage.url, passage.text)):
        raise ValueError("Every document needs a title, URL and text")
    url = urlsplit(passage.url)
    if url.scheme != "https" or not url.hostname or url.username or url.password or re.search(r"[\s\\]", passage.url):
        raise ValueError("Use a public HTTPS source URL without credentials")
    if len(passage.text) > 2_000_000:
        raise ValueError("Split large documents before indexing")
    # Overlap one sentence where possible, and bound even unpunctuated text.
    group = []
    for sentence in re.split(r"(?<=[.!?۔])\s+", " ".join(passage.text.split())):
        for start in range(0, len(sentence), 900):
            part = sentence[start:start+900]
            if group and len(" ".join(group + [part])) > 1100:
                yield " ".join(group)
                group = group[-1:] if len(group[-1])+len(part) < 1100 else []
            group.append(part)
    if group:
        yield " ".join(group)


def build(path, source, encoder=ENCODER):
    weights = np.load(encoder, allow_pickle=False) if encoder.is_file() else initial()
    if weights.shape != (BUCKETS, DIM) or weights.dtype != np.float32 or not np.isfinite(weights).all():
        raise ValueError("Incompatible encoder")
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    # On Windows a private TemporaryDirectory gives its files an owner-only
    # ACL that survives a move. Inherit the destination folder's permissions.
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".sqlite3")
    os.close(handle)
    temp = Path(name)
    try:
        with closing(connect(temp)) as db, db:
            db.executescript(f"""
                CREATE TABLE encoder (weights BLOB NOT NULL);
                CREATE TABLE docs (id INTEGER PRIMARY KEY, title TEXT, url TEXT, body TEXT, roman TEXT, aliases TEXT);
                CREATE VIRTUAL TABLE lexical USING fts5(title, body);
                CREATE VIRTUAL TABLE vectors USING vec0(embedding float[{DIM}] distance_metric=cosine);
                PRAGMA user_version=1;
            """)
            db.execute("INSERT INTO encoder VALUES (?)", (weights.tobytes(),))
            for doc in source:
                for chunk in chunks(doc):
                    key = hashlib.sha256(chunk.casefold().encode()).digest()
                    if key in seen:
                        continue
                    heading = doc.title + " " + doc.aliases
                    vector = embed(heading + " " + chunk, weights)
                    if not vector.any():
                        continue
                    seen.add(key)
                    row = db.execute("INSERT INTO docs(title,url,body,roman,aliases) VALUES (?,?,?,?,?)",
                                     (doc.title, doc.url, chunk, doc.roman_urdu, doc.aliases)).lastrowid
                    db.execute("INSERT INTO lexical(rowid,title,body) VALUES (?,?,?)",
                               (row, " ".join(words(heading)), " ".join(words(chunk))))
                    db.execute("INSERT INTO vectors(rowid,embedding) VALUES (?,?)", (row, vector.tobytes()))
            if not seen:
                raise ValueError("No passages to index")
            db.execute("INSERT INTO lexical(lexical) VALUES ('optimize')")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return len(seen)


@lru_cache(maxsize=1)
def read_weights(path, revision):
    with closing(connect(path, readonly=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Rebuild the vector database")
        return np.frombuffer(db.execute("SELECT weights FROM encoder").fetchone()[0], np.float32).reshape(BUCKETS, DIM)


def search(path, query, limit=8):
    tokens = list(dict.fromkeys(words(query)))[:24]
    if not tokens or not path.is_file():
        return []
    revision = path.stat().st_mtime_ns
    vector = embed(query, read_weights(path, revision))
    match = " OR ".join(f'"{t}"' for t in tokens)
    with closing(connect(path, readonly=True)) as db:
        dense = db.execute("SELECT rowid FROM vectors WHERE embedding MATCH ? AND k=40 ORDER BY distance",
                           (vector.tobytes(),)).fetchall()
        lexical = db.execute("SELECT rowid FROM lexical WHERE lexical MATCH ? ORDER BY bm25(lexical, 2, 1) LIMIT 40",
                             (match,)).fetchall()
        # Fuse positions rather than mixing BM25 and cosine magnitudes.
        fused = {}
        for rows in (lexical, dense):
            for rank, (key,) in enumerate(rows, 1):
                fused[key] = fused.get(key, 0.) + 1/(30+rank)
        ranked = []
        wanted = set(tokens)
        for key, score in fused.items():
            title, url, body, roman, aliases = db.execute(
                "SELECT title,url,body,roman,aliases FROM docs WHERE id=?", (key,)).fetchone()
            content = set(words(body))
            header = set(words(title + " " + aliases))
            coverage = len(wanted & (content | header)) / len(wanted)
            hits = len(wanted & content)
            gain = .035 * coverage + .025 * hits / len(wanted)
            if " ".join(tokens) in " ".join(words(body)):
                gain += .018
            ranked.append((score + gain, key, Passage(title, body, url, aliases, roman_urdu=roman)))
        return [item[2] for item in sorted(ranked, reverse=True)[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=database_path())
    parser.add_argument("--encoder", type=Path, default=ENCODER)
    parser.add_argument("--add", type=Path, action="append", default=[], help="Reviewed public JSONL")
    parser.add_argument("--query", help="Search an existing snapshot without rebuilding it")
    args = parser.parse_args()
    if args.query:
        for row in search(args.output, args.query, 3):
            print(row.title, row.url, row.text[:140])
        return
    count = build(args.output, documents(args.add), args.encoder)
    print(f"Indexed {count} passages in {args.output}")
    print("Encoder", args.encoder if args.encoder.is_file() else "seeded feature projection (untrained)")


if __name__ == "__main__":
    main()
