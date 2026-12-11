"""Collect recent public questions and their accepted answers for offline ranking."""

import gzip
import html
import json
import re
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .freshness import write_artifact
from .knowledge import ARTIFACTS

COMMUNITY = ARTIFACTS / "knowledge" / "stackoverflow-2026.json"
TAGS = ("python", "javascript", "php", "sql", "django", "laravel", "pandas", "typescript")


def api(resource, **params):
    query = urlencode({"site": "stackoverflow", **params})
    request = Request(f"https://api.stackexchange.com/2.3/{resource}?{query}", headers={"User-Agent": "DanishAI-Research/1.0"})
    with urlopen(request, timeout=12) as response:
        data = response.read(4_000_000)
    payload = json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)
    if payload.get("backoff"):
        raise RuntimeError("Stack Exchange requested a backoff. Try the collection again later.")
    return payload["items"]


def plain_text(value):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def collect():
    now = datetime.now(timezone.utc)
    start = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
    end = min(int(now.timestamp()), 1798761599)
    questions = {}
    for tag in TAGS:
        rows = api("questions", tagged=tag, pagesize=70, fromdate=start, todate=end, sort="creation", order="desc")
        for row in rows:
            if row.get("accepted_answer_id") and not row.get("closed_date") and row.get("score", -1) >= 0:
                questions.setdefault(row["accepted_answer_id"], (tag, row))
    answers = {}
    ids = list(questions)
    for offset in range(0, len(ids), 100):
        batch = ";".join(map(str, ids[offset:offset + 100]))
        answers.update((row["answer_id"], row) for row in api(f"answers/{batch}", pagesize=100, filter="withbody"))

    records = []
    for answer_id, (tag, question) in questions.items():
        answer = answers.get(answer_id)
        if not answer or not answer.get("is_accepted") or not start <= answer["creation_date"] <= end:
            continue
        title = plain_text(question["title"])
        passage = plain_text(answer.get("body", ""))
        if len(title) < 15 or len(passage) < 55:
            continue
        records.append({
            "tag": tag,
            "question": title,
            "question_url": question["link"],
            "question_author": html.unescape(question.get("owner", {}).get("display_name", "")),
            "answer": passage[:2200],
            "answer_url": f"https://stackoverflow.com/a/{answer_id}",
            "author": html.unescape(answer.get("owner", {}).get("display_name", "")),
            "published_at": datetime.fromtimestamp(answer["creation_date"], timezone.utc).isoformat(),
        })
    if len(records) < 40:
        raise RuntimeError("The API returned too few usable 2026 answers. Existing artifacts were retained.")
    write_artifact(COMMUNITY, {"collected_at": now.isoformat(), "license": "CC BY-SA 4.0", "records": records})
    print(f"Collected {len(records)} accepted answers from 2026.")


if __name__ == "__main__":
    collect()
