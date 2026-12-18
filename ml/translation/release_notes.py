"""Retrieve version-specific announcements from official project publishers."""

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from http.client import HTTPException
from time import monotonic, time
from urllib.request import Request, urlopen

from .freshness import CurrentAnswer, FRESH, RegistryUnavailable, live_release, lookup_text, packages_in
from .knowledge import language_is_roman


NOTES_INTENT = re.compile(
    r"\b(?:features?|changes?|changed|change\s*log|release notes|what(?:'s| is) new|breaking|naya|naye|tabdeel[iy]an)\b", re.I,
)
OTHER_TASK = re.compile(r"^\s*(?:please\s+)?(?:translate|convert|rewrite|compare)\b|\b(?:password|api key|private key)\b|@", re.I)
RELATION = re.compile(r"\b(?:compared (?:with|to)|versus|vs\.?|different from)\b", re.I)
VERSION_TOKEN = r"(?:v)?(\d{1,3}(?:\.\d{1,3}){0,2})(?:\.x)?(?![\w.-])"
REPOSITORY = re.compile(r"(?<![\w./])(?:https://github\.com/)?([A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9][A-Za-z0-9._-]{0,99})(?![\w./-])", re.I)
MARKDOWN_HEADING = re.compile(r"(?m)^(#{2,4})\s+(.+)$")
RST_HEADING = re.compile(r"(?m)^(\S[^\n]*)\n([=~*-])\2{3,}[ \t]*$")
FENCE = re.compile(r"(?ms)^(`{3,}|~{3,})[^\n]*\n.*?^\1[ \t]*$")


@dataclass(frozen=True)
class ReleaseNotes:
    product: str
    version: str
    url: str
    highlights: tuple[str, ...]


def version_near(text, alias):
    match = re.search(rf"(?:{alias})\s+(?:(?:version|ver)\s+)?{VERSION_TOKEN}", text, re.I)
    if match:
        return match[1]
    return None


def fetch_notes(url):
    request = Request(url, headers={"User-Agent": "AsterAI/1.0 (https://github.com/MuhammadHamxa12/aster-ai)"})
    with urlopen(request, timeout=4) as response:
        body = response.read(1_000_001)
    if len(body) > 1_000_000:
        raise ValueError("Release notes exceed retrieval limit.")
    return body.decode("utf-8-sig")


def plain(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r":\w+:`([^`<>]+)(?:\s*<[^>]*>)?`", r"\1", text)
    text = re.sub(r"<[^>]*>|https?://\S+", "", text)
    text = re.sub(r"\s+by\s+@[\w-]+.*$", "", text)
    return " ".join(text.strip(" `*#").split())[:190].rstrip()


def markdown_highlights(text, product, series):
    section = re.search(rf"(?ms)^##[ \t]+{re.escape(product)}[ \t]+{re.escape(series)}[ \t]*\n(.*?)(?=^##[ \t]|\Z)", text, re.I)
    if not section:
        return ()
    content = FENCE.sub("", section[1])
    headings = list(MARKDOWN_HEADING.finditer(content))
    highlights = []
    for i, heading in enumerate(headings):
        title = plain(heading[2])
        if heading[1] != "###" or not title or title.casefold().startswith("minimal breaking"):
            continue
        end = headings[i + 1].start() if i + 1 < len(headings) else len(content)
        lines = content[heading.end():end].splitlines()
        line = next((line.strip() for line in lines if re.match(r"^\s*[A-Za-z]", line)), "")
        sentence = plain(re.split(r"(?<=[.!?])\s+", line, maxsplit=1)[0])
        words = sentence.split()
        excerpt = " ".join(words[:17]) + ("…" if len(words) > 17 else "")
        highlights.append(f"**{title}** — {excerpt}" if excerpt else title)
    return tuple(highlights[:10])


def rst_highlights(text, python=False):
    headings = list(RST_HEADING.finditer(text))
    wanted = r"summary.*highlights" if python else r"what.?s new in django\s+\d+(?:\.\d+)?|major new features"
    main = next((i for i, match in enumerate(headings) if re.fullmatch(wanted, match[1], re.I)), None)
    if main is None:
        return ()
    anchor = headings[main]
    following = headings[main + 1:]
    boundary = next((match.start() for match in following if match[2] == anchor[2]), len(text))
    if python:
        section = text[anchor.end():boundary]
        return tuple(bullet for item in re.findall(r"(?m)^\*\s+(.+(?:\n[ \t]+[^\n]+)*)", section)
                     if (bullet := plain(item)))[:9]
    return tuple(plain(match[1]) for match in following if match.start() < boundary
                 and not re.search(r"minor features", match[1], re.I))[:9]


def versioned_document(repository, version):
    parts = version.split(".")
    major = parts[0]
    series = ".".join(parts[:2])
    if repository == "laravel/framework" and (len(parts) == 1 or parts[1:] == ["0"]):
        source = f"https://laravel.com/docs/{major}.x/releases#laravel-{major}"
        raw = f"https://raw.githubusercontent.com/laravel/docs/{major}.x/releases.md"
        return ReleaseNotes("Laravel", major, source, markdown_highlights(fetch_notes(raw), "Laravel", major))
    if repository == "django/django" and len(parts) == 2:
        source = f"https://docs.djangoproject.com/en/{series}/releases/{series}/"
        raw = f"https://raw.githubusercontent.com/django/django/stable/{series}.x/docs/releases/{series}.txt"
        return ReleaseNotes("Django", series, source, rst_highlights(fetch_notes(raw)))
    if repository == "python/cpython" and len(parts) == 2:
        source = f"https://docs.python.org/{series}/whatsnew/{series}.html"
        raw = f"https://raw.githubusercontent.com/python/cpython/{series}/Doc/whatsnew/{series}.rst"
        return ReleaseNotes("Python", series, source, rst_highlights(fetch_notes(raw), python=True))
    return None


def github_release(repository, tag):
    api = f"https://api.github.com/repos/{repository}/releases/"
    variants = [f"tags/v{tag}", f"tags/{tag}"] if tag else ["latest"]
    for path in variants:
        try:
            data = json.loads(fetch_notes(api + path))
        except (OSError, ValueError, HTTPException):
            continue
        returned = data.get("tag_name")
        if (data.get("draft") or data.get("prerelease") or not isinstance(returned, str)
                or not re.fullmatch(r"v?\d{1,3}(?:\.\d{1,3}){0,2}", returned)
                or (tag and returned.removeprefix("v") != tag)):
            continue
        text = FENCE.sub("", data.get("body") or "")
        items = re.findall(r"(?m)^\s*[-*]\s+(.+)$", text)
        highlights = tuple(item for line in items if not re.match(r"^\s*(?:full changelog|new contributors?)\b", line, re.I)
                           and len(item := plain(line)) > 8)[:8]
        if highlights:
            return ReleaseNotes(repository.rsplit("/", 1)[-1], returned.removeprefix("v"),
                                f"https://github.com/{repository}/releases/tag/{returned}", highlights)
    return None


@lru_cache(maxsize=128)
def lookup_notes(repository, version, series_only, bucket):
    try:
        if version:
            document = versioned_document(repository, version)
            if document and document.highlights:
                return document
        if not series_only:
            return github_release(repository, version)
    except (OSError, ValueError, TypeError, AttributeError, HTTPException):
        return None
    return None


def release_notes_answer(job):
    text = lookup_text(job.text.strip())
    if (os.environ.get("ASTER_LIVE_SOURCES", "1") != "1" or len(text) > 220 or "\n" in text
            or OTHER_TASK.search(text) or RELATION.search(text) or job.explicit_translation()):
        return None
    if not NOTES_INTENT.search(text):
        return None
    packages = packages_in(text)
    if len(packages) > 1:
        return None
    package = packages[0] if packages else None
    explicit_repo = REPOSITORY.search(text)
    if package:
        repository, alias = package.repository, package.alias
    elif explicit_repo:
        repository, alias = explicit_repo[1], re.escape(explicit_repo[1])
    elif re.search(r"\bpython\b", text, re.I):
        repository, alias = "python/cpython", "python"
    else:
        return None
    version = version_near(text, alias)
    if not version and explicit_repo and explicit_repo[1].casefold() == repository.casefold():
        version = version_near(text, re.escape(explicit_repo[1]))
    series_only = False
    if not version and package and FRESH.search(text) and repository in {"laravel/framework", "django/django"}:
        try:
            version = live_release(package, None, int(time() // 300)).version
        except RegistryUnavailable:
            return None
        version = version.split(".")[0] if repository == "laravel/framework" else ".".join(version.split(".")[:2])
        series_only = True
    elif not version and not FRESH.search(text):
        return None
    notes = lookup_notes(repository, version, series_only, int(monotonic() // 300))
    if not notes:
        return None
    title = (f"**{notes.product} {notes.version}** ki official release notes se highlights"
             if language_is_roman(text) else f"**{notes.product} {notes.version}** official release highlights")
    return CurrentAnswer(title + "\n\n" + "\n".join(f"- {value}" for value in notes.highlights),
                         ((f"{notes.product} · Official release notes", notes.url, ""),))
