"""Resolve current software-release questions against official public registries."""

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

PKT = timezone(timedelta(hours=5), "PKT")
SNAPSHOT = Path(__file__).parent / "artifacts" / "releases" / "verified.json"
HISTORY = SNAPSHOT.with_name("history.json")
VERSION = re.compile(r"v?(\d+(?:\.\d+){1,3})", re.I)
EXACT_VERSION = re.compile(r"\bv?\d+(?:\.\d+){1,3}\b", re.I)
RELEASE = re.compile(r"\b(?:versions?|releases?|stable|updates?)\b", re.I)
FRESH = re.compile(
    r"\b(?:latest|current(?:ly)?|newest|aaj|ajj|abhi|today|tonight|tomorrow|"
    r"right now|as of now|this (?:week|month|year)|recent(?:ly)?|live)\b", re.I,
)
LIVE_FACT = re.compile(
    r"\b(?:news|headlines|weather|forecast|temperature|prices?|exchange rate|score|results?|"
    r"schedule|election|rates?|release|version|updates?|happening|khabar|mausam)\b", re.I,
)
QUESTION = re.compile(r"\?|\b(?:what|who|when|which|kitna|kitni|kaun|kaise|konsa|knsa|kia|kya|batao)\b", re.I)
LOCAL_INSTALL = re.compile(r"\b(?:installed|my (?:app|project)|our project|this project|(?:mere|mera|meri|hamare|is) project)\b", re.I)
FOLLOWUP = re.compile(
    r"(?:aur\s+|and\s+|is(?:ka|ki|ke)\s+|us(?:ka|ki|ke)\s+|what(?:'s| is)\s+)?"
    r"(?:the\s+)?(?:latest|current|newest|abhi|aaj)(?:\s+(?:stable|version|release|kya|kia|hai|ha|now))*[?.!]*", re.I,
)
NAMED_FOLLOWUP = re.compile(r"(?:aur|or|and|ya|what about|how about)\s+(.+?)(?:\s+(?:ka|ki|ke))?[?.!]*", re.I)
ROMAN_URDU = re.compile(r"\b(?:ka|ke|ki|knsa|konsa|chal|rha|kia|kya|hai|ha|batao|ajj)\b", re.I)
INTENT_WORD = re.compile(r"(?<![\w./-])[a-zA-Z]{5,8}(?![\w/-]|\.\w)")
VERSION_FILLER = frozenset((
    "what what's which is the of for and or aur please now bhai bahi "
    "ka ki ke k kya kia hai ha hain he konsa konsi kon sa knsa knsi chal rha raha rahi "
    "aya aye aaya aayi batao btao latest current newest abhi stable version release"
).split())
WRITING_TASK = re.compile(r"^\s*(?:please\s+)?(?:translate|convert|correct|fix|rewrite|draft|write|summari[sz]e)\b", re.I)


@lru_cache(maxsize=256)
def lookup_word(word):
    """Correct one omitted, extra or transposed letter in routing keywords only."""
    for key in ("latest", "current", "newest", "version", "release"):
        if len(key) == len(word):
            if any(word[:i] + word[i:i+2][::-1] + word[i+2:] == key for i in range(len(word)-1)):
                return key
        elif abs(len(key) - len(word)) == 1:
            short, long = sorted((word, key), key=len)
            # Preserve prefixes, plurals and inflections such as "released".
            if any(long[:i] + long[i+1:] == short for i in range(1, len(long)-1)):
                return key
    return word


def lookup_text(text):
    """Normalize for routing without modifying the saved message or model input."""
    def corrected(match):
        word = match[0].lower()
        replacement = lookup_word(word)
        return match[0] if replacement == word else replacement

    return INTENT_WORD.sub(corrected, text)


@dataclass(frozen=True)
class Package:
    name: str
    registry: str
    key: str
    alias: str
    repository: str

    @property
    def source(self):
        if self.registry == "PHP.net":
            return "https://www.php.net/downloads.php"
        domains = {"Packagist": "https://packagist.org/packages/", "PyPI": "https://pypi.org/project/",
                   "npm": "https://www.npmjs.com/package/", "GitHub": "https://github.com/"}
        return domains[self.registry] + self.key + ("/releases/latest" if self.registry == "GitHub" else "")

    @property
    def endpoint(self):
        if self.registry == "PHP.net":
            return "https://www.php.net/releases/index.php?json"
        domains = {
            "Packagist": ("https://repo.packagist.org/p2/", ".json"),
            "PyPI": ("https://pypi.org/pypi/", "/json"),
            "npm": ("https://registry.npmjs.org/", "/latest"),
            "GitHub": ("https://api.github.com/repos/", "/releases/latest"),
        }
        prefix, suffix = domains[self.registry]
        return prefix + self.key + suffix


PACKAGES = (
    Package("Laravel Framework", "Packagist", "laravel/framework", r"laravel(?:/framework)?", "laravel/framework"),
    Package("PHP", "PHP.net", "php", r"php", "php/php-src"),
    Package("Django", "PyPI", "Django", r"django", "django/django"),
    Package("FastAPI", "PyPI", "fastapi", r"fastapi", "fastapi/fastapi"),
    Package("Flask", "PyPI", "Flask", r"flask", "pallets/flask"),
    Package("React Native", "npm", "react-native", r"react[ -]native", "facebook/react-native"),
    Package("React", "npm", "react", r"react(?:\.js|js)?(?![ -]native)", "facebook/react"),
    Package("Next.js", "npm", "next", r"next\.?js", "vercel/next.js"),
    Package("Vue", "npm", "vue", r"vue(?:\.js|js)?", "vuejs/core"),
    Package("TypeScript", "npm", "typescript", r"typescript", "microsoft/TypeScript"),
    Package("Node.js", "GitHub", "nodejs/node", r"node(?:\.js|js)", "nodejs/node"),
    Package("PyTorch", "PyPI", "torch", r"pytorch", "pytorch/pytorch"),
    Package("NumPy", "PyPI", "numpy", r"numpy", "numpy/numpy"),
    Package("TensorFlow", "PyPI", "tensorflow", r"tensorflow", "tensorflow/tensorflow"),
    Package("pandas", "PyPI", "pandas", r"pandas", "pandas-dev/pandas"),
    Package("scikit-learn", "PyPI", "scikit-learn", r"(?:scikit[- ]learn|sklearn)", "scikit-learn/scikit-learn"),
)


@dataclass(frozen=True)
class Release:
    version: str
    published_at: str
    checked_at: str


@dataclass(frozen=True)
class CurrentAnswer:
    text: str
    references: tuple = ()


class RegistryUnavailable(Exception):
    pass


def get_json(url):
    headers = {"User-Agent": "AsterAI-ReleaseLookup/1.0", "Accept": "application/json"}
    contact = os.environ.get("TARJUMA_REGISTRY_CONTACT", "").strip()
    if contact:
        headers["User-Agent"] += f" (mailto={contact})"
    try:
        with urlopen(Request(url, headers=headers), timeout=7) as result:
            return json.loads(result.read(12_000_000))
    except (HTTPException, OSError, ValueError) as exc:
        raise RegistryUnavailable from exc


def as_datetime(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else None
    except (AttributeError, ValueError):
        return None


def stable(value):
    match = VERSION.fullmatch(value) if isinstance(value, str) else None
    return match[1] if match else None


def checked_release(package, major=None):
    data = get_json(package.endpoint)
    now = datetime.now(timezone.utc)
    try:
        if package.registry == "Packagist":
            versions = []
            for row in data["packages"][package.key]:
                version = stable(row.get("version"))
                published = as_datetime(row.get("time", ""))
                if version and published and published <= now and (major is None or int(version.split(".")[0]) == major):
                    versions.append((version, published.isoformat()))
            version, date = max(versions, key=lambda item: tuple(map(int, item[0].split("."))))
        elif package.registry == "PHP.net":
            versions = []
            for row in data.values():
                version = stable(row.get("version"))
                if version and not row.get("museum"):
                    published = datetime.strptime(row["date"], "%d %b %Y").replace(tzinfo=timezone.utc)
                    if published <= now and (major is None or int(version.split(".")[0]) == major):
                        versions.append((version, published.isoformat()))
            version, date = max(versions, key=lambda item: tuple(map(int, item[0].split("."))))
        elif package.registry == "PyPI":
            version = stable(data["info"]["version"])
            date = min(row["upload_time_iso_8601"] for row in data["urls"] if not row.get("yanked"))
        elif package.registry == "npm":
            version, date = stable(data["version"]), ""
        else:
            if data.get("draft") or data.get("prerelease"):
                raise ValueError("Unstable release")
            version, date = stable(data["tag_name"]), data["published_at"]
    except (KeyError, TypeError, ValueError) as exc:
        raise RegistryUnavailable from exc
    published = as_datetime(date) if date else None
    if not version or (date and (published is None or published > now)):
        raise RegistryUnavailable
    return Release(version, date, now.isoformat())


@lru_cache(maxsize=96)
def live_release(package, major, bucket):
    return checked_release(package, major)


def snapshot_release(package, major):
    if major is not None:
        return None
    try:
        record = Release(**json.loads(SNAPSHOT.read_text(encoding="utf-8"))[package.key])
        checked = as_datetime(record.checked_at)
        now = datetime.now(timezone.utc)
        if stable(record.version) and checked and timedelta(0) <= now - checked <= timedelta(hours=24):
            return record
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def packages_in(text):
    matches = []
    for package in PACKAGES:
        match = re.search(rf"\b{package.alias}\b", text, re.I)
        if match:
            matches.append((match.start(), package))
    return [package for _, package in sorted(matches, key=lambda item: item[0])]


def needs_freshness(text):
    year = str(datetime.now(PKT).year)
    return bool((FRESH.search(text) or (year in text and LIVE_FACT.search(text)))
                and (LIVE_FACT.search(text) or QUESTION.search(text)))


def version_request(text):
    text = lookup_text(text)
    if RELEASE.search(text) and (needs_freshness(text) or re.search(r"(?:versions?|releases?)\s*\??$", text, re.I)):
        return True
    # Accept short requests like "Django latest" and "PHP ka version kia hai?"
    # without treating "latest PHP news" or "PHP version history" as version requests.
    if not (FRESH.search(text) or RELEASE.search(text)):
        return False
    for package in packages_in(text):
        text = re.sub(rf"\b{package.alias}\b", " ", text, flags=re.I)
    tokens = re.findall(r"[\w']+|[^\s?!.,]", text.casefold())
    return bool(tokens) and set(tokens) <= VERSION_FILLER


def current_answer(job):
    if job.explicit_translation() or WRITING_TASK.search(job.text):
        return None
    text = lookup_text(job.text.strip())
    if EXACT_VERSION.search(text) and not FRESH.search(text):
        return None
    packages = packages_in(text)
    topic = text
    followup = FOLLOWUP.fullmatch(text)
    named = NAMED_FOLLOWUP.fullmatch(text)
    if packages and named:
        named = (
            any(re.fullmatch(package.alias, named[1], re.I) for package in packages)
            and any(version_request(previous) and packages_in(previous) for previous, _ in job.history)
        )
    if not packages and followup:
        for previous, _ in reversed(job.history):
            if packages := packages_in(previous):
                topic = lookup_text(previous)
                break
    version_question = packages and (followup or named or version_request(text))
    if not version_question and not needs_freshness(text):
        return None
    roman = ROMAN_URDU.search(text)
    if not version_question:
        return CurrentAnswer(
            "Is sawal ki aaj ki information main kisi connected source se verify nahi kar saka."
            if roman else "I could not verify current information for this question from a connected source."
        )
    answers = [package_answer(package, topic, text, roman) for package in packages]
    return CurrentAnswer(
        "\n\n".join(answer.text for answer in answers),
        tuple(reference for answer in answers for reference in answer.references),
    )


def package_answer(package, topic, text, roman):
    if LOCAL_INSTALL.search(text):
        command = {"laravel/framework": "php artisan --version", "php": "php --version"}.get(package.key)
        return CurrentAnswer(
            f"{package.name} ka installed version check karne ke liye {command} chalao."
            if command and roman else f"Run {command} to check the installed {package.name} version."
            if command else
            "This question refers to an installed version. Check the dependency in your project."
        )
    series = re.search(rf"\b{package.alias}\s+v?(\d{{1,2}})(?:\.x)?(?![\d.])", topic, re.I)
    major = int(series[1]) if series else None
    sources = ((f"{package.registry} · {package.name}", package.source, ""),)
    if major is not None and package.registry not in {"Packagist", "PHP.net"}:
        return CurrentAnswer("This lookup verifies the overall stable release. See the registry for that version series.", sources)
    if re.search(r"\b(?:upcoming|next release|beta|preview|prerelease|nightly)\b", text, re.I):
        return CurrentAnswer("This lookup verifies stable releases. See the publisher for preview or upcoming release information.", sources)
    cached = False
    try:
        record = live_release(package, major, int(datetime.now(timezone.utc).timestamp() // 300))
    except RegistryUnavailable:
        record = snapshot_release(package, major)
        cached = True
    if record is None:
        return CurrentAnswer(
            f"Abhi {package.name} ka current stable version {package.registry} se verify nahi ho saka."
            if roman else f"I could not verify the current stable {package.name} version with {package.registry}.",
            sources,
        )
    checked = as_datetime(record.checked_at).astimezone(PKT).strftime("%d %b %Y, %H:%M PKT")
    name = package.name + (f" {major}.x" if major is not None else "")
    if cached:
        heading = (
            f"{name} ka last verified stable version **{record.version}** tha. Live recheck abhi available nahi tha."
            if roman else f"The last verified stable {name} version was **{record.version}**. A live recheck was unavailable."
        )
    else:
        heading = (
            f"{name} ka latest stable version **{record.version}** hai."
            if roman else f"The latest stable {name} version is **{record.version}**."
        )
    published = as_datetime(record.published_at)
    date_line = f"\n\nRelease date **{published:%d %b %Y}**." if published else ""
    return CurrentAnswer(heading + date_line + f"\n\n{package.registry} verification **{checked}**.", sources)


def refresh_snapshot():
    records, failures = {}, []
    for package in PACKAGES:
        try:
            records[package.key] = asdict(checked_release(package))
        except RegistryUnavailable:
            failures.append(package.name)
    if not records:
        raise RegistryUnavailable("No release registry was reachable.")
    write_artifact(SNAPSHOT, records)
    return records, failures


def write_artifact(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def refresh_history():
    """Collect dated 2026 stable-release metadata for training the passage ranker."""
    now = datetime.now(timezone.utc)
    records = []
    failures = []
    for package in PACKAGES:
        try:
            rows = get_json(f"https://api.github.com/repos/{package.repository}/releases?per_page=30")
            if not isinstance(rows, list):
                raise RegistryUnavailable
        except RegistryUnavailable:
            failures.append(package.name)
            continue
        for row in rows:
            tag = row.get("tag_name")
            version = stable(tag)
            published = as_datetime(row.get("published_at"))
            if not version or not published or published.year != 2026 or published > now:
                continue
            if row.get("draft") or row.get("prerelease"):
                continue
            records.append({
                "package": package.name,
                "version": version,
                "published_at": published.isoformat(),
                "url": f"https://github.com/{package.repository}/releases/tag/{tag}",
            })
    if not records:
        raise RegistryUnavailable("No stable 2026 release metadata was returned.")
    write_artifact(HISTORY, {"collected_at": now.isoformat(), "records": records})
    return records, failures


if __name__ == "__main__":
    snapshot, snapshot_failures = refresh_snapshot()
    print(f"Verified {len(snapshot)} current package versions. Unavailable: {', '.join(snapshot_failures) or 'none'}.")
    history, history_failures = refresh_history()
    print(f"Collected {len(history)} stable 2026 releases. Unavailable: {', '.join(history_failures) or 'none'}.")
