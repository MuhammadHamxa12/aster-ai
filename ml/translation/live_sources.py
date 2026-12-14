"""Look up public topics without sending the full conversation to a search provider."""

import json
import os
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from http.client import HTTPException
from time import monotonic
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from .freshness import CurrentAnswer, needs_freshness
from .knowledge import DETAIL_FOLLOWUP, WORD, detail_context, language_is_roman


WIKI = "https://en.wikipedia.org/w/api.php"
NEWS = "https://news.google.com/rss/search"
USER_AGENT = "AsterAI/1.0 (https://github.com/MuhammadHamxa12/aster-ai)"
QUESTION = re.compile(
    r"\?|\b(?:what|who|when|where|why|how|explain|define|describe|tell me|"
    r"kia|kya|kon|kaun|kyun|kaise|batao|btao|samjhao|hota|hoti|hai)\b", re.I,
)
NEWS_REQUEST = re.compile(r"\b(?:news|headlines|khabar|khabrein|updates?|what happened|kya hua)\b", re.I)
PRIVATE_OR_TASK = re.compile(
    r"@|https?://|\b(?:password|api key|private key|my account|my address|my phone|my file|my order)\b|"
    r"^\s*(?:please\s+)?(?:translate|convert|correct|fix|rewrite|draft|write|summari[sz]e)\b", re.I,
)
FILLER = set((
    "a an and are about all at can could define describe do does explain for from give how in is it its me of on or please "
    "tell that the this to was were what when where which who why with would you kia kya kon kaun kyun kaise k ka ke ki "
    "ha hai hain he hota hoti batao btao samjhao bataiye kro karo ma mein main sab aur "
    "latest recent today current news headlines update updates khabar khabrein aaj ajj abhi now happened hua"
).split())


def public_terms(text):
    return tuple(word.casefold() for word in WORD.findall(text) if word.casefold() not in FILLER)


def public_question(job):
    message = job.text.strip()
    detail = bool(DETAIL_FOLLOWUP.fullmatch(message))
    previous = detail_context(job) if detail else None
    subject = previous[0] if previous else message
    if (detail and previous is None) or job.explicit_translation() or not (QUESTION.search(subject) or NEWS_REQUEST.search(subject)):
        return None
    if len(subject) > 180 or "\n" in subject or PRIVATE_OR_TASK.search(subject):
        return None
    words = public_terms(subject)
    if not 1 <= len(words) <= 8 or not any(word.isalpha() for word in words) or any(len(word) > 32 for word in words):
        return None
    return subject, words, detail


def fetch(endpoint, params):
    request = Request(f"{endpoint}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=4) as response:
        return response.read(256_001)


@lru_cache(maxsize=256)
def wiki_articles(words, detail, cache_bucket):
    params = {
        "action": "query", "generator": "search", "gsrsearch": " ".join(words), "gsrlimit": 4,
        "gsrnamespace": 0, "prop": "extracts|pageprops", "ppprop": "disambiguation", "explaintext": 1,
        "exchars": 1200 if detail else 850, "exlimit": 4, "format": "json", "formatversion": 2,
    }
    if not detail:
        params["exintro"] = 1
    payload = fetch(WIKI, params)
    if len(payload) > 256_000:
        return ()
    return json.loads(payload).get("query", {}).get("pages", [])


def stem(word):
    return word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word


def article_answer(words, detail, roman):
    query = {stem(word) for word in words}
    articles = wiki_articles(words, detail, int(monotonic() // 900))
    for article in sorted(articles, key=lambda page: page.get("index", 999)):
        title, extract, page_id = article.get("title"), article.get("extract"), article.get("pageid")
        if (not isinstance(title, str) or not isinstance(extract, str) or not isinstance(page_id, int)
                or "disambiguation" in article.get("pageprops", {}) or not extract.strip()):
            continue
        title_words = {stem(word) for word in public_terms(title)}
        leads = [part.strip() for part in re.split(r"(?<=[.!?])\s+", extract) if part.strip()]
        if not leads or not (query & title_words):
            continue
        lead_words = {stem(word) for word in public_terms(" ".join(leads[:3]))}
        if not query <= title_words | lead_words or (len(query) == 1 and len(title_words) > 2):
            continue
        excerpts = [line for line in leads if line.endswith((".", "!", "?")) and not line.startswith("==")]
        article_text = " ".join(excerpts[:4 if detail else 2])[:1000].strip()
        if not article_text:
            continue
        link = f"https://en.wikipedia.org/?curid={page_id}"
        intro = "Wikipedia se English excerpt" if roman else "Wikipedia excerpt"
        return CurrentAnswer(f"**{title}**\n\n{intro}\n\n{article_text}", ((f"Wikipedia · {title}", link, ""),))
    return None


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
    subject, words, detail = search
    roman = language_is_roman(job.text) or (detail and language_is_roman(subject))
    try:
        if NEWS_REQUEST.search(subject) or needs_freshness(subject):
            year = str(datetime.now(timezone.utc).year)
            news_words = tuple(word for word in words if word != year)
            if news_words and not any(re.fullmatch(r"(?:19|20)\d{2}", word) for word in news_words):
                return news_answer(news_words, roman)
            return None
        return article_answer(words, detail, roman)
    except (ValueError, TypeError, OSError, AttributeError, HTTPException, ElementTree.ParseError):
        return None
    return None
