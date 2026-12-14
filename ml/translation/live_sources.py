"""Look up public topics without sending the full conversation to a search provider."""

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from html import unescape
from http.client import HTTPException
from time import monotonic
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from .freshness import CurrentAnswer, needs_freshness
from .knowledge import DETAIL_FOLLOWUP, WORD, Passage, PassageIndex, detail_context, language_is_roman, load_knowledge, reference_notes


WIKI = "https://en.wikipedia.org/w/api.php"
NEWS = "https://news.google.com/rss/search"
MDN = "https://developer.mozilla.org/api/v1/search"
BRAVE = "https://api.search.brave.com/res/v1/llm/context"
USER_AGENT = "AsterAI/1.0 (https://github.com/MuhammadHamxa12/aster-ai)"
SEARCH_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="aster-retrieval")
QUESTION = re.compile(
    r"\?|\b(?:what|who|when|where|why|how|explain|define|describe|tell me|"
    r"kia|kya|kon|kaun|kyun|kyu|q|ku|kaise|batao|btao|samjhao|hota|hoti|hai|compare|difference)\b", re.I,
)
NEWS_REQUEST = re.compile(r"\b(?:news|headlines|khabar|khabrein|updates?|what happened|kya hua)\b", re.I)
APPLICATIONS = re.compile(r"\b(?:why|kyun|kyu|ku|q|importance|important|benefits?|applications?|uses?|use cases?|zaroori|zaruri|zrori|zroori|fa[iy]d[ae]|istemal)\b", re.I)
USAGE_CUES = re.compile(r"\b(?:used|uses|applications?|enables?|helps?|benefits?|advantages?|effective|allows?|valuable|recognition|improves?)\b", re.I)
WEB_TOPIC = re.compile(r"\b(?:html|css|javascript|web api|dom|flexbox|css grid|fetch api|http headers?)\b", re.I)
PRIVATE_OR_TASK = re.compile(
    r"@|https?://|\b(?:password|api key|private key|my account|my address|my phone|my file|my order)\b|"
    r"^\s*(?:please\s+)?(?:translate|convert|correct|fix|rewrite|draft|write|summari[sz]e)\b", re.I,
)
FILLER = set((
    "a an and are about all at can could define describe do does explain for from give how in is it its me of on or please "
    "tell that the this to was were what when where which who why with would you kia kya kon kaun kyun kaise k ka ke ki "
    "ha hai hain he hota hoti batao btao samjhao bataiye kro karo ma mein main sab aur "
    "latest recent today current news headlines update updates khabar khabrein aaj ajj abhi now happened hua"
    " kyu ku q importance important benefit benefits application applications use uses cases case zaroori zaruri zrori zroori"
    " faida faide fayda fayde istemal useful compare difference between versus vs works work"
).split())
RELEASE_FILLER = {"bhai", "bahi", "new", "naya", "naye", "introduced", "features", "feature", "aye", "aaye", "changed", "changes"}
RELEASE_QUERY = re.compile(r"\b(?:features?|changed|changes|what(?:'s| is) new|release notes)\b", re.I)


@dataclass(frozen=True)
class SearchQuery:
    words: tuple[str, ...]
    intent: str
    roman: bool
    detail: bool
    fresh: bool


def public_terms(text):
    return tuple(word.casefold() for word in WORD.findall(text) if word.casefold() not in FILLER)


def public_question(job):
    message = job.text.strip()
    detail = bool(DETAIL_FOLLOWUP.fullmatch(message))
    words = public_terms(message)
    previous = detail_context(job) if detail or not words else None
    subject = previous[0] if previous else message
    if (detail and previous is None) or job.explicit_translation() or not (QUESTION.search(subject) or NEWS_REQUEST.search(subject)):
        return None
    if len(subject) > 180 or "\n" in subject or PRIVATE_OR_TASK.search(subject):
        return None
    words = public_terms(subject) if previous else words
    if RELEASE_QUERY.search(subject) and any(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){0,2}", word) for word in words):
        words = tuple(word for word in words if word not in RELEASE_FILLER)
    if not 1 <= len(words) <= 8 or not any(word.isalpha() for word in words) or any(len(word) > 32 for word in words):
        return None
    roman = language_is_roman(message) or bool(re.search(r"\b(?:kyu|ku|q|zrori|zroori|zaruri|zaroori)\b", message, re.I))
    roman = roman or bool(previous and language_is_roman(subject))
    fresh = bool(NEWS_REQUEST.search(subject) or needs_freshness(subject))
    intent = "release" if RELEASE_QUERY.search(subject) else (
        "applications" if APPLICATIONS.search(message if not detail else subject) else "background"
    )
    return SearchQuery(words, intent, roman, detail, fresh)


def fetch(endpoint, params, headers=None):
    request = Request(f"{endpoint}?{urlencode(params)}", headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urlopen(request, timeout=4) as response:
        return response.read(256_001)


@lru_cache(maxsize=256)
def wiki_articles(words, detail, cache_bucket):
    params = {
        "action": "query", "generator": "search", "gsrsearch": " ".join(words), "gsrlimit": 4,
        "gsrnamespace": 0, "prop": "extracts|pageprops", "ppprop": "disambiguation", "explaintext": 1,
        "exintro": 1, "exlimit": 4, "format": "json", "formatversion": 2,
    }
    params.update({"exsentences": 10} if detail else {"exchars": 850})
    payload = fetch(WIKI, params)
    if len(payload) > 256_000:
        return ()
    return json.loads(payload).get("query", {}).get("pages", [])


def stem(word):
    return word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word


def wiki_passages(words, detail):
    articles = wiki_articles(words, detail, int(monotonic() // 900))
    passages = []
    for article in articles:
        title, extract, page_id = article.get("title"), article.get("extract"), article.get("pageid")
        if (not isinstance(title, str) or not isinstance(extract, str) or not isinstance(page_id, int)
                or "disambiguation" in article.get("pageprops", {}) or not extract.strip()):
            continue
        link = f"https://en.wikipedia.org/?curid={page_id}"
        passages.extend(chunk_page(title, link, extract, "Wikipedia"))
    return passages


def chunk_page(title, url, text, provider):
    cleaned = re.sub(r"(?m)^\s*={2,}.*?={2,}\s*$", "", text)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    sentences = [" ".join(sentence.split()) for sentence in sentences if sentence.endswith((".", "!", "?"))]
    return [Passage(title, " ".join(sentences[start:start + 2]), url, provider)
            for start in range(0, min(len(sentences), 10))]


@lru_cache(maxsize=128)
def mdn_passages(words, cache_bucket):
    payload = json.loads(fetch(MDN, {"q": " ".join(words), "locale": "en-US"}))
    passages = []
    for row in payload.get("documents", [])[:4]:
        path = row.get("mdn_url", "")
        if not path.startswith("/en-US/docs/"):
            continue
        lines = row.get("highlight", {}).get("body", [])
        text = " ".join([row.get("summary", ""), *lines[:3]])
        text = unescape(re.sub(r"<[^>]+>", "", text))
        passages.extend(chunk_page(row.get("title", "MDN Web Docs"), "https://developer.mozilla.org" + path, text, "MDN"))
    return passages


@lru_cache(maxsize=128)
def brave_passages(words, intent, fresh, cache_bucket):
    key = os.environ.get("ASTER_BRAVE_API_KEY", "").strip()
    if not key:
        return []
    query = " ".join(words)
    if intent == "applications":
        query += " applications and benefits"
    elif intent == "release":
        query += " official release notes new features"
    params = {"q": query, "maximum_number_of_urls": 4, "maximum_number_of_tokens": 1536,
              "context_threshold_mode": "balanced", "operators": "false"}
    if fresh:
        params["freshness"] = "pm"
    payload = json.loads(fetch(BRAVE, params, {"X-Subscription-Token": key, "Accept": "application/json"}))
    passages = []
    for row in payload.get("grounding", {}).get("generic", [])[:4]:
        url = row.get("url", "")
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            continue
        for text in row.get("snippets", [])[:4]:
            if isinstance(text, str):
                passages.extend(chunk_page(row.get("title") or parsed.hostname, url, text[:1600], parsed.hostname))
    return passages


def provider_result(provider, *args):
    try:
        return provider(*args)
    except (ValueError, TypeError, OSError, AttributeError, HTTPException, ElementTree.ParseError):
        return None


def local_passages(words):
    index, weights = load_knowledge()
    matches = index.candidates(" ".join(words), limit=6)
    if weights:
        matches.sort(key=lambda item: sum(weight * value for weight, value in zip(weights, item[1])), reverse=True)
    passages = []
    for position, _, count in matches[:3]:
        note = index.passages[position]
        if count and note.url.startswith("https://"):
            passages.extend(chunk_page(note.title, note.url, note.text, urlparse(note.url).hostname or "Reference"))
    return passages


def retrieve(query):
    time_bucket = int(monotonic() // (300 if query.fresh else 900))
    providers = []
    if not query.fresh:
        providers.append((wiki_passages, (query.words, query.detail or query.intent == "applications")))
        if WEB_TOPIC.search(" ".join(query.words)):
            providers.append((mdn_passages, (query.words, time_bucket)))
    if os.environ.get("ASTER_BRAVE_API_KEY", "").strip():
        providers.append((brave_passages, (query.words, query.intent, query.fresh, time_bucket)))
    if len(providers) == 1:
        provider, args = providers[0]
        return provider_result(provider, *args) or []
    futures = [SEARCH_POOL.submit(provider_result, provider, *args) for provider, args in providers]
    if not futures:
        return []
    done, pending = wait(futures, timeout=4.5)
    for future in pending:
        future.cancel()
    return [passage for future in futures if future in done for passage in (future.result() or [])]


def reviewed_applications(query):
    if query.intent != "applications" or query.fresh:
        return None
    topic = " ".join(query.words)
    for note in reference_notes():
        if topic in note.definition_terms and note.applications:
            paragraphs = note.roman_applications if query.roman and note.roman_applications else note.applications
            return CurrentAnswer("\n\n".join(paragraphs), ((note.title, note.url, ""),))
    return None


def compose(query, passages):
    if not passages:
        return None
    words = {stem(word) for word in query.words}
    index = PassageIndex(passages)
    candidates = index.candidates(" ".join(query.words), limit=24)
    ranked = []
    for order, (position, features, _) in enumerate(candidates):
        passage = passages[position]
        title_words = {stem(word) for word in public_terms(passage.title)}
        body_words = {stem(word) for word in public_terms(passage.text)}
        if not words <= title_words | body_words or not (words & title_words or words <= body_words):
            continue
        if len(words) == 1 and len(title_words) > 2 and passage.aliases == "Wikipedia":
            continue
        usage = bool(USAGE_CUES.search(passage.text))
        score = 2 * features[1] + features[2] + features[3] + (3 if words == title_words else 0)
        if query.intent == "applications" and usage:
            score += 2
        ranked.append((score, -order, passage, usage))
    if not ranked:
        return None
    ranked.sort(key=lambda row: row[:2], reverse=True)
    lead = ranked[0]
    title = "Relevant source excerpts" if not query.roman else "Relevant sources se maloomat (English)"
    if query.intent == "applications" and not lead[3]:
        title = "Source background" if not query.roman else "Source se background (English)"
    references = []
    sections = []
    for _, _, passage, _ in ranked:
        if passage.url in {url for _, url, _ in references}:
            continue
        # Keep each extract short and linked to the page it came from.
        if passage.aliases != "Wikipedia" and len(passage.text.split()) > 24:
            text = " ".join(passage.text.split()[:24]) + "…"
        else:
            text = passage.text[:650]
        sections.append(f"**{passage.title}**\n\n{text}")
        references.append((f"{passage.aliases} · {passage.title}", passage.url, ""))
        if len(references) >= (2 if query.detail else 1):
            break
    return CurrentAnswer(f"{title}\n\n" + "\n\n".join(sections), tuple(references))


def related_sources(query, passages):
    words = {stem(word) for word in query.words}
    matches = []
    for passage in passages:
        title = {stem(word) for word in public_terms(passage.title)}
        body = {stem(word) for word in public_terms(passage.text)}
        overlap = len(words & (title | body))
        if words & title and overlap >= max(2, (len(words) + 1) // 2):
            matches.append((overlap, len(words & title), passage))
    matches.sort(key=lambda item: item[:2], reverse=True)
    references = {}
    for _, _, passage in matches:
        references.setdefault(passage.url, (f"{passage.aliases} · {passage.title}", passage.url, ""))
        if len(references) >= 3:
            break
    if not references:
        return None
    text = ("Exact jawab verify nahi hua. Yeh relevant pages mile hain." if query.roman
            else "I couldn't verify a direct answer. These pages are related to your question.")
    return CurrentAnswer(text, tuple(references.values()))


@lru_cache(maxsize=128)
def news_items(words, cache_bucket):
    payload = fetch(NEWS, {"q": " ".join(words) + " when:14d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    if len(payload) > 256_000 or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", payload, re.I):
        return ()
    return tuple(ElementTree.fromstring(payload).findall("./channel/item")[:25])


def news_answer(words, roman):
    current = datetime.now(timezone.utc)
    query = {stem(word) for word in words}
    headlines, references = [], []
    seen = set()
    for item in news_items(words, int(monotonic() // 300)):
        title = (item.findtext("title") or "").strip()
        publisher = (item.findtext("source") or "").strip()
        url = item.findtext("link") or ""
        parsed = urlparse(url)
        if (not title or not publisher or parsed.scheme != "https" or parsed.netloc != "news.google.com"
                or not parsed.path.startswith(("/rss/articles/", "/articles/"))):
            continue
        headline = title.removesuffix(f" - {publisher}")
        if headline.casefold() in seen or not query <= {stem(word) for word in public_terms(headline)}:
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (ValueError, TypeError):
            continue
        if published.tzinfo is None or not current - timedelta(days=14) <= published <= current + timedelta(hours=1):
            continue
        seen.add(headline.casefold())
        headlines.append(f"- {headline} ({publisher}, {published.date().isoformat()})")
        references.append((f"{publisher} · {published.date().isoformat()}", url, ""))
        if len(headlines) == 3:
            break
    if not headlines:
        return None
    intro = "Is topic par recent headlines" if roman else "Recent headlines on this topic"
    return CurrentAnswer(f"**{intro}**\n\n" + "\n".join(headlines), tuple(references))


def live_answer(job):
    if os.environ.get("ASTER_LIVE_SOURCES", "1") != "1" or not (search := public_question(job)):
        return None
    if answer := reviewed_applications(search):
        return answer
    if search.fresh:
        year = str(datetime.now(timezone.utc).year)
        news_words = tuple(word for word in search.words if word != year)
        if news_words and not any(re.fullmatch(r"(?:19|20)\d{2}", word) for word in news_words):
            if news := provider_result(news_answer, news_words, search.roman):
                return news
        passages = retrieve(search)
        return compose(search, passages) or related_sources(search, passages)
    passages = retrieve(search)
    return (compose(search, passages) or compose(search, provider_result(local_passages, search.words) or [])
            or related_sources(search, passages))
