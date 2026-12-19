"""Look up public topics without sending the full conversation to a search provider."""

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from html import unescape
from http.client import HTTPException
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from . import docs_search
from .freshness import CurrentAnswer, RELEASE, lookup_text, needs_freshness
from .knowledge import DETAIL_FOLLOWUP, WORD, Passage, PassageIndex, language_is_roman, load_knowledge, reference_notes
from .web_pages import Block, WebPage, parse_page, read_public_page


WIKI = "https://en.wikipedia.org/w/api.php"
NEWS = "https://news.google.com/rss/search"
MDN = "https://developer.mozilla.org/api/v1/search"
BRAVE = "https://api.search.brave.com/res/v1/llm/context"
MWMBL = "https://api.mwmbl.org/api/v2/search/"
USER_AGENT = "AsterAI/1.0 (https://github.com/MuhammadHamxa12/aster-ai)"
SEARCH_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="aster-retrieval")
logger = logging.getLogger(__name__)
MWMBL_LOCK = Lock()
_mwmbl_next_request = 0.0
QUESTION = re.compile(
    r"\?|\b(?:what|who|when|where|why|how|explain|define|describe|tell me|"
    r"kia|kya|kon|kaun|kyun|kyu|q|ku|kaise|batao|btao|samjhao|hota|hoti|hai|compare|difference)\b", re.I,
)
NEWS_REQUEST = re.compile(r"\b(?:news|headlines|khabar|khabrein|updates?|what happened|kya hua)\b", re.I)
RECENT_REQUEST = re.compile(r"\b(?:latest|newest|recent|today|current|right now|aaj|ajj|abhi|headlines|news)\b", re.I)
YEAR = re.compile(r"\b(20\d{2})\b")
OUTCOME_REQUEST = re.compile(r"\b(?:winner|won|result|results|jeeta|jeeti|jeet\s+gaya)\b", re.I)
OUTCOME_HINT = re.compile(r"\b(?:wins?|won|winner|champions?|beats?|defeats?|victory|lift(?:s|ed)?|award(?:ed|s)?|claims?)\b", re.I)
DIRECT_OUTCOME = re.compile(r"\b(?:wins?|won|beats?|defeats?|defeated|crowned|victory|lifts?|lifted|awarded|claims?|clinches?)\b", re.I)
PREVIEW = re.compile(r"\b(?:predictions?|betting|odds|picks?|preview|who will)\b", re.I)
SIDE_STORY = re.compile(r"\b(?:prize money|how much|odds|betting|ratings|commercial|revenues?)\b", re.I)
APPLICATIONS = re.compile(r"\b(?:why|kyun|kyu|ku|q|importance|important|benefits?|applications?|uses?|use cases?|zaroori|zaruri|zrori|zroori|fa[iy]d[ae]|istemal)\b", re.I)
USAGE_CUES = re.compile(r"\b(?:used|uses|applications?|enables?|helps?|benefits?|advantages?|effective|allows?|valuable|recognition|improves?)\b", re.I)
WEB_TOPIC = re.compile(r"\b(?:html|css|javascript|web api|dom|flexbox|css grid|fetch api|http headers?)\b", re.I)
WHICH = r"(?:k(?:o|au|ou)?n\s*s[aei])"
LIST_REQUEST = re.compile(
    rf"\b(?:{WHICH}|list(?: of)?|examples|types|kinds of|what are some|which .+? (?:is|are) used)\b", re.I,
)
CONTEXT_PREFIX = re.compile(
    r"^(?:(?:bhai|bahi|bro|please)\s+)*(?P<area>[\w-]+(?:\s+[\w-]+){0,3}?)\s+(?:ma|mein|main|me)\s+"
    rf"(?=(?:{WHICH}|kia|kya|kaise|kyun)\b)", re.I,
)
CONTEXT_SUFFIX = re.compile(r"\b(?:used|useful)\s+(?:in|for)\s+([\w-]+(?:\s+[\w-]+){0,4})[?!.]*$", re.I)
DETAIL_REQUEST = re.compile(r"\b(?:detail(?:ed|s)?|deatil|in depth|step by step|tafseel)\b", re.I)
TOPIC_FOLLOWUP = re.compile(
    r"(?:(?:aur|and|please|ab|show me|give me|in ki|in ke|iske|iski|is ki|is ke|its)\s+)*"
    r"(?:examples|types|list|uses|benefits|applications|why|kyun|kyu|ku|latest news|latest updates?)"
    r"(?:\s+(?:batao|btao|do|dikhao|please|bhi|kro|karo))*[.!?]*", re.I,
)
LIST_SECTION = re.compile(r"\b(?:examples?|implementations?|types|categories|variants|components|technologies|sources|members|"
                          r"families|classification|distributions|products|services)\b", re.I)
DETAIL_SECTION = re.compile(r"\b(?:process|how .* works|stages?|steps?|architecture|workflow|components|applications?|examples?|limitations?)\b", re.I)
LIST_LABELS = {"name", "product", "database", "example", "type", "license", "description", "item"}
ACRONYM_EXPANSIONS = {"rag": ("retrieval", "augmented", "generation"), "llm": ("large", "language", "model"),
                      "dbms": ("database", "management", "system"), "nlp": ("natural", "language", "processing"),
                      "ml": ("machine", "learning"), "ai": ("artificial", "intelligence")}
PRIVATE_OR_TASK = re.compile(
    r"@|https?://|\b(?:password|api key|private key|my account|my address|my phone|my file|my order|my name|my email)\b|"
    r"^\s*(?:please\s+)?(?:translate|convert|correct|fix|rewrite|draft|write|summari[sz]e)\b", re.I,
)
FILLER = set((
    "a an and are about all at can could define describe do does explain for from give how in is it its me of on or please "
    "tell that the this to was were what when where which who why with would you kia kya kon kaun kyun kaise k ka ke ki "
    "ha hai hain he hota hoti batao btao samjhao bataiye kro karo ma mein main sab aur "
    "latest recent today current news headlines update updates khabar khabrein aaj ajj abhi now happened hua"
    " kyu ku q importance important benefit benefits application applications use uses cases case zaroori zaruri zrori zroori"
    " faida faide fayda fayde istemal useful compare difference between versus vs works work"
    " bhai bahi kis ne mujhe ap mujhy zara thora please bro hey hello hi salam thanks thank okay ok ko"
    " knsi knse konsi konse kaunsi kaunse kounsi kounse detail detailed details deatil tafseel some"
    " knsa konsa kaunsa kounsa kesy kese kaisy smjhao bta btado bata btayein samjha dein krna"
    " krta krti krte karta karti karte kaam hotay hote hoti hen hn hyn yar yaar bhi"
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
    year: int | None = None
    recent: bool = False
    outcome: bool = False
    context: tuple[str, ...] = ()
    relation: str = ""
    focus: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchResults:
    passages: tuple[Passage, ...]
    dated: CurrentAnswer | None = None
    suggestion: str = ""
    no_hits: bool = False
    official: CurrentAnswer | None = None


def public_terms(text):
    return tuple(word.casefold() for word in WORD.findall(text) if word.casefold() not in FILLER)


def concept_terms(subject, words):
    """Identify an explicitly scoped concept without dropping constraints on the main search."""
    prefix = re.fullmatch(r"(.+?)\s+(?:ma|mein|main|me)\s+(.+)", subject, re.I)
    suffix = re.fullmatch(r"(.+?)\s+(?:in|within)\s+(.+)", subject, re.I)
    if prefix:
        topic = public_terms(prefix[2])
    elif suffix:
        topic = public_terms(suffix[1])
    else:
        topic = tuple(w for w in words if w not in docs_search.INDEXES)
    if (0 < len(topic) < len(words) and set(topic) < set(words)
            and all(w.isalpha() for w in words) and len(words) <= 8):
        return topic
    return ()


def split_topic_context(subject):
    prefix = CONTEXT_PREFIX.match(subject)
    if prefix:
        area = public_terms(prefix["area"])
        # A year or version belongs to the requested fact, even in a prefix.
        if area and all(word.isalpha() or "-" in word for word in area):
            return subject[prefix.end():], area
    suffix = CONTEXT_SUFFIX.search(subject)
    if suffix and LIST_REQUEST.search(subject):
        return subject[:suffix.start()], public_terms(suffix[1])
    return subject, ()


VOLATILE = re.compile(
    r"\b(?:prices?|exchange rate|weather|forecast|stock price|currently|president|prime minister|ceo|"
    r"mausam|qeemat|live scores?)\b", re.I
)


def public_question(job):
    message = job.text.strip()
    if job.explicit_translation() or PRIVATE_OR_TASK.search(message):
        return None
    expand = DETAIL_FOLLOWUP.fullmatch(message)
    if expand or TOPIC_FOLLOWUP.fullmatch(message):
        # Re-parse the previous public question locally. Never send reply text.
        if not job.history:
            return None
        previous = public_question(replace(job, text=job.history[-1][0], history=job.history[:-1]))
        if not previous:
            return None
        previous = replace(previous, roman=previous.roman or language_is_roman(message))
        if expand:
            return replace(previous, detail=True)
        if RECENT_REQUEST.search(message):
            return replace(previous, intent="background", recent=True, fresh=True)
        return replace(previous, intent="list" if LIST_REQUEST.search(message) else "applications")
    detail = bool(DETAIL_REQUEST.search(message))
    subject = lookup_text(message)
    subject = re.sub(r"\b(node|next)\.js\b", r"\1js", subject, flags=re.I)
    subject = re.sub(r"\b(vue|react)\.js\b", r"\1", subject, flags=re.I)
    if len(subject) > 420:
        return None
    topic, area = split_topic_context(subject)
    topic = re.sub(rf"\b{WHICH}\b", " ", topic, flags=re.I)
    words = public_terms(topic)
    if RELEASE.search(subject):
        words = tuple(word for word in words if word not in {"chal", "rha", "raha", "rahi", "aye", "aya", "aaya", "aayi"})
    context = tuple(token for word in area for token in ACRONYM_EXPANSIONS.get(word, (word,)))
    explicitly_public = QUESTION.search(subject) or NEWS_REQUEST.search(subject)
    if not explicitly_public and (not 1 <= len(words) <= 6 or "\n" in subject
                                  or re.search(r"\b(?:i|you|my|our|mera|meri|mujhe)\b", subject, re.I)):
        return None
    if RELEASE_QUERY.search(subject) and any(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){0,2}", word) for word in words):
        words = tuple(word for word in words if word not in RELEASE_FILLER)
    if any(len(word) > 32 for word in words):
        return None
    words = tuple(dict.fromkeys(words))[:12]
    if not words or not any(word.isalpha() for word in words):
        return None
    roman = language_is_roman(message) or bool(re.search(
        rf"\b(?:kyu|ku|q|zrori|zroori|zaruri|zaroori|{WHICH}|deatil)\b", message, re.I,
    ))
    requested_year = YEAR.search(subject)
    recent = bool(RECENT_REQUEST.search(subject) or needs_freshness(subject)
                  or (not requested_year and VOLATILE.search(subject)))
    year = int(requested_year[1]) if requested_year else None
    fresh = bool(year or recent or NEWS_REQUEST.search(subject))
    if RELEASE_QUERY.search(subject):
        intent = "release"
    elif LIST_REQUEST.search(subject) and not re.search(r"\b(?:linked|array|python) list\b", subject, re.I):
        intent = "list"
        words = tuple(word for word in words if word not in {"list", "examples", "types", "kinds", "different"})
    elif APPLICATIONS.search(subject):
        intent = "applications"
    else:
        intent = "background"
    if len(words) == 1:
        words = ACRONYM_EXPANSIONS.get(words[0], words)
    if not words:
        return None
    # Preserve a relation discarded by stop-word removal, e.g. "author of X".
    relation = ""
    if not fresh and intent == "background" and re.match(r"^(?:what|who) (?:is|was) ", subject, re.I):
        left, separator, right = topic.casefold().partition(" of ")
        if separator and public_terms(left) and public_terms(right) and public_terms(left) + public_terms(right) == words:
            verb = subject.casefold().split()[1]
            relation = " ".join((verb, "the", *public_terms(left), "of", *public_terms(right)))
    focus = concept_terms(subject, words) if not fresh and intent == "background" and not relation else ()
    return SearchQuery(words, intent, roman, detail, fresh, year, recent, bool(OUTCOME_REQUEST.search(subject)),
                       context, relation, focus)


def fetch(endpoint, params, headers=None):
    request = Request(f"{endpoint}?{urlencode(params)}", headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urlopen(request, timeout=4) as response:
        return response.read(256_001)


@lru_cache(maxsize=256)
def wiki_articles(words, detail, cache_bucket, *, full_text=False):
    params = {
        "action": "query", "generator": "search", "gsrsearch": " ".join(words), "gsrlimit": 4,
        "gsrinfo": "suggestion|rewrittenquery|totalhits",
        "gsrnamespace": 0, "prop": "extracts|pageprops", "ppprop": "disambiguation", "explaintext": 1,
        "exintro": 1, "exlimit": 4, "format": "json", "formatversion": 2,
    }
    if full_text:
        # Search the requested combination in article bodies, including
        # topics whose introduction never mentions the specific concept.
        del params["exintro"]
        # MediaWiki limits multi-page extracts to intros. Request a single
        # complete article under the same 256 KB transfer cap.
        params["gsrlimit"] = params["exlimit"] = 1
    else:
        params.update({"exsentences": 10} if detail else {"exchars": 850})
    payload = fetch(WIKI, params)
    if len(payload) > 256_000:
        raise ValueError("Oversized search response")
    return json.loads(payload).get("query", {})


def stem(word):
    return word.removesuffix("s") if len(word) > 4 and not word.endswith("ss") else word


def wiki_passages(words, detail, full_text=False):
    result = wiki_articles(words, detail, int(monotonic() // 900), full_text=full_text)
    passages = []
    for article in result.get("pages", []):
        title, extract, page_id = article.get("title"), article.get("extract"), article.get("pageid")
        if (not isinstance(title, str) or not isinstance(extract, str) or not isinstance(page_id, int)
                or "disambiguation" in article.get("pageprops", {}) or not extract.strip()):
            continue
        link = f"https://en.wikipedia.org/?curid={page_id}"
        if full_text:
            wanted = {stem(word) for word in words}
            title_terms = {stem(word) for word in public_terms(title)}
            for line in extract.splitlines():
                if not line or line.startswith("=") or len(line) > 7500:
                    continue
                for passage in chunk_page(title, link, line, "Wikipedia"):
                    body = {stem(w) for w in public_terms(passage.text)}
                    if wanted <= body | title_terms and len(wanted & body) >= max(2, len(wanted) - 1):
                        passages.append(passage)
                if len(passages) >= 15:
                    break
        else:
            passages.extend(chunk_page(title, link, extract, "Wikipedia"))
    info = result.get("searchinfo") or {}
    return SearchResults(tuple(passages), suggestion=info.get("suggestion") or info.get("rewrittenquery") or "",
                         no_hits=info.get("totalhits") == 0)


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


@lru_cache(maxsize=192)
def mwmbl_passages(words, intent, freshness_year, fresh, cache_bucket):
    global _mwmbl_next_request
    with MWMBL_LOCK:
        now = monotonic()
        if now < _mwmbl_next_request:
            raise OSError("Anonymous web search rate limited locally.")
        _mwmbl_next_request = now + 1.05
    query = " ".join(words)
    if fresh and freshness_year and str(freshness_year) not in words:
        query = f"{freshness_year} {query}"
    if intent == "release":
        query += " official release notes"
    elif intent == "applications":
        query += " applications benefits"
    key = os.environ.get("ASTER_MWMBL_API_KEY", "").strip()
    headers = {"X-API-Key": key} if key else {}
    try:
        payload = json.loads(fetch(MWMBL, {"q": query}, headers))
    except HTTPError as exc:
        if exc.code == 429:
            with MWMBL_LOCK:
                _mwmbl_next_request = monotonic() + 60
        raise
    passages = []
    for row in payload.get("results", [])[:12]:
        url, title, text = row.get("url"), row.get("title"), row.get("content")
        if not all(isinstance(value, str) and value.strip() for value in (url, title, text)):
            continue
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            continue
        text = " ".join(text.split())[:600]
        passages.append(Passage(title[:200], text, url, f"{parsed.hostname} via Mwmbl"))
    return passages


def provider_result(provider, *args):
    try:
        return provider(*args)
    except (ValueError, TypeError, OSError, AttributeError, HTTPException, ElementTree.ParseError) as exc:
        # Do not log the query, request URL or API credentials.
        logger.info("Lookup %s failed (%s)", getattr(provider, "__name__", "provider"), type(exc).__name__)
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
    docs = docs_search.scope(query) if os.environ.get("ASTER_GENERAL_WEB", "1") == "1" else None
    if docs:
        official = SEARCH_POOL.submit(provider_result, docs_search.documentation_answer, query, *docs, time_bucket, nearby_spelling)
    if query.fresh:
        providers.append((news_for_query, (query,)))
    else:
        wiki_terms = tuple(query.relation.split()[2:]) if query.relation else query.focus or query.words
        providers.append((wiki_passages, (wiki_terms, query.detail or query.intent == "applications")))
        if WEB_TOPIC.search(" ".join(query.words)):
            providers.append((mdn_passages, (query.words, time_bucket)))
    scoped_words = tuple(dict.fromkeys((*query.words, *query.context)))[:14]
    if os.environ.get("ASTER_BRAVE_API_KEY", "").strip():
        providers.append((brave_passages, (scoped_words, query.intent, query.fresh, time_bucket)))
    if os.environ.get("ASTER_GENERAL_WEB", "1") == "1":
        year = query.year or (datetime.now(timezone.utc).year if query.fresh else None)
        providers.append((mwmbl_passages, (scoped_words, query.intent, year, query.fresh, time_bucket)))
    futures = [SEARCH_POOL.submit(provider_result, provider, *args) for provider, args in providers]
    # Do not keep a verified publisher answer waiting for slower indexes.
    start = monotonic()
    if docs:
        ready, _ = wait([official], timeout=5)
        if ready and (answer := official.result()):
            for other in futures:
                other.cancel()
            return SearchResults((), official=answer)
        official.cancel()
    done, pending = wait(futures, timeout=max(0, 4.5 - (monotonic() - start)))
    for future in pending:
        future.cancel()
    results = [future.result() for future in futures if future in done]
    wiki = next((result for result in results if isinstance(result, SearchResults)), SearchResults(()))
    if query.focus and not query.fresh:
        # A spell checker only sees the concept. Restore all qualifiers before
        # a second search, so a product name is never silently replaced.
        fixed = corrected_topic(query.focus, wiki.suggestion)
        changes = dict(zip(query.focus, fixed)) if fixed else {}
        suggestion = " ".join(changes.get(word, word) for word in query.words) if fixed else ""
        wiki = replace(wiki, suggestion=suggestion)
    passages = tuple(passage for result in results if isinstance(result, list) for passage in result)
    dated = next((result for result in results if isinstance(result, CurrentAnswer)), None)
    return replace(wiki, passages=wiki.passages + passages, dated=dated)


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
    context = {stem(word) for word in query.context}
    index = PassageIndex(passages)
    first = {}
    for passage in passages:
        first.setdefault(passage.url, passage)
    candidates = index.candidates(" ".join(query.words), limit=24)
    ranked = []
    for order, (position, features, _) in enumerate(candidates):
        passage = passages[position]
        if passage.text.count(")") > passage.text.count("("):
            continue
        if passage.aliases.endswith(" via Mwmbl") and (
            re.search(r"\b(?:gist\.github\.com|speakerdeck\.com|slideshare\.net)\b", passage.aliases)
            or re.search(r"\b(?:sign in to|log in to|enable javascript|accept cookies)\b", passage.text, re.I)
        ):
            continue
        if query.relation and not supports_relation(query, passage.text):
            continue
        title_words = {stem(word) for word in public_terms(passage.title)}
        body_words = {stem(word) for word in public_terms(passage.text)}
        if not words <= title_words | body_words or len(words & body_words) < max(1, (len(words) + 1) // 2):
            continue
        if len(words) == 1 and len(title_words) > 2 and passage.aliases == "Wikipedia":
            continue
        usage = bool(USAGE_CUES.search(passage.text))
        score = 2 * features[1] + features[2] + features[3] + (3 if words == title_words else 0)
        if passage.aliases == "Wikipedia" and first[passage.url] is passage and words <= title_words:
            score += 2
        if set(query.focus) <= set(public_terms(passage.title)) and query.focus:
            score += 1
        score += 0.4 * len(context & (title_words | body_words)) / max(1, len(context))
        if query.intent == "applications" and usage:
            score += 2
        ranked.append((score, -order, passage, usage))
    if not ranked:
        return None
    ranked.sort(key=lambda row: row[:2], reverse=True)
    lead = ranked[0]
    title = ""
    if query.intent == "applications" and not lead[3]:
        title = "Source background" if not query.roman else "Source se background (English)"
    references = []
    sections = []
    used_titles = set()
    for _, _, passage, _ in ranked:
        title_key = re.sub(r"\s*[-|]\s*wikipedia\s*$", "", passage.title, flags=re.I).casefold()
        if title_key in used_titles or passage.url in {url for _, url, _ in references}:
            continue
        used_titles.add(title_key)
        # Keep each extract short and linked to the page it came from.
        text = passage.text[:650]
        if passage.aliases != "Wikipedia" and len(text.split()) > 60:
            first = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
            text = first if len(first.split()) <= 60 else " ".join(text.split()[:60]) + "…"
        sections.append(text if not query.detail else f"**{passage.title}**\n\n{text}")
        references.append((f"{passage.aliases} · {passage.title}", passage.url, ""))
        if len(references) >= (2 if query.detail else 1):
            break
    return CurrentAnswer("\n\n".join(filter(None, [title, *sections])), tuple(references))


def supports_relation(query, text):
    verb, _, topic = query.relation.split(" ", 2)
    left, right = topic.split(" of ", 1)
    # Allow a qualifier between the attribute and "of". Require the
    # requested tense and a whole object, in either sentence order.
    phrase = re.escape(left) + r"(?: \w+)? of (?:the )?" + re.escape(right)
    return bool(re.search(rf"\b(?:{verb} (?:the )?{phrase}|{phrase} {verb})\b", text, re.I))


def related_sources(query, passages):
    topic = tuple(stem(word) for word in query.words if not YEAR.fullmatch(word))
    words = set(topic)
    if not words:
        return None
    matches = []
    for passage in passages:
        if query.relation and not supports_relation(query, passage.title + " " + passage.text):
            continue
        title = {stem(word) for word in public_terms(passage.title)}
        body_tokens = tuple(stem(word) for word in public_terms(passage.text))
        body = set(body_tokens)
        title_matches = len(words & title)
        overlap = len(words & (title | body))
        phrase = any(body_tokens[start:start + len(topic)] == topic for start in range(len(body_tokens)))
        if words <= title or (title_matches >= 2 and overlap >= (2 * len(words) + 2) // 3) or (title_matches and phrase):
            matches.append((overlap, title_matches, passage))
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


@lru_cache(maxsize=64)
def read_wiki_page(page_id, bucket):
    body = fetch(WIKI, {"action": "parse", "pageid": page_id, "prop": "text", "format": "json", "formatversion": 2})
    if len(body) > 256_000:
        # Large articles exceed the HTML budget. Request the compact outline
        # instead of parsing truncated JSON or increasing the download limit.
        outline = fetch(WIKI, {"action": "parse", "pageid": page_id, "prop": "sections",
                               "format": "json", "formatversion": 2})
        sections = json.loads(outline).get("parse", {}).get("sections", [])
        blocks = []
        group = ""
        for section in sections[:300]:
            label = unescape(re.sub(r"<[^>]+>", "", section.get("line", ""))).strip()
            if section.get("level") == "2":
                group = label
            elif section.get("level") == "3" and group:
                blocks.append(Block(group, "subheading", label))
        return WebPage(tuple(blocks), ())
    text = json.loads(body).get("parse", {}).get("text", "")
    return parse_page(text)


def load_page(passage, bucket):
    url = urlparse(passage.url)
    page_id = parse_qs(url.query).get("curid", [""])[0]
    if url.hostname == "en.wikipedia.org" and page_id.isdigit():
        return read_wiki_page(page_id, bucket)
    return read_public_page(passage.url, bucket)


def candidate_pages(query, passages):
    words = {stem(word) for word in query.words if not YEAR.fullmatch(word)}
    context = {stem(word) for word in query.context}
    selected = {}
    for passage in passages:
        title = {stem(word) for word in public_terms(passage.title)}
        body = {stem(word) for word in public_terms(passage.text)}
        overlap = len(words & (title | body))
        title_matches = len(words & title)
        if not title_matches or overlap < max(1, (2 * len(words) + 2) // 3):
            continue
        if len(words) <= 3 and not words <= title | body:
            continue
        listing = query.intent == "list" and title == words | {"list"}
        score = (listing, title == words, words <= title, title_matches, overlap,
                 len(context & (title | body)), passage.aliases == "Wikipedia")
        if passage.url not in selected or score > selected[passage.url][0]:
            selected[passage.url] = (score, passage)
    return [passage for _, passage in sorted(selected.values(), key=lambda item: item[0], reverse=True)[:2]]


def verified_page_date(page, query):
    today = datetime.now(timezone.utc).date()
    for date in sorted(page.dates, reverse=True):
        try:
            day = datetime.fromisoformat(date.replace("Z", "+00:00")).date()
        except ValueError:
            continue
        if day > today or (query.year is not None and day.year != query.year):
            continue
        if query.recent and (today - day).days > 14:
            continue
        return day.isoformat()
    return None


def list_from_page(page):
    sections = {}
    for block in page.blocks:
        if block.kind == "subheading":
            if not re.search(r"\b(?:types|categories|approaches|models|classifications?|variants|implementations)\b",
                             block.heading, re.I):
                continue
        elif block.kind not in {"li", "tr"} or not LIST_SECTION.search(block.heading):
            continue
        value = block.text.split(" | ", 1)[0].strip()
        if (not 2 <= len(value) <= 82 or not any(c.isalpha() for c in value)
                or value.casefold() in LIST_LABELS or value.lower().startswith("other ")):
            continue
        sections.setdefault(block.heading, {})[value.casefold()] = value
    if sections and page.blocks[0].kind == "subheading":
        return [f"{heading} — {value}" for heading, values in sections.items() if len(values) >= 2
                for value in values.values()][:12]
    values = max(sections.values(), key=len, default={})
    return list(values.values()) if len(values) >= 3 else []


def rank_list_examples(examples, passages, primary_url, query):
    words = set(query.words)
    titles = {" " + " ".join(public_terms(passage.title)) + " " for passage in passages
              if passage.url != primary_url and words & set(public_terms(passage.title + " " + passage.text))}
    return sorted(examples, key=lambda example: -sum(f" {example.casefold()} " in title for title in titles))[:12]


def page_matches(page, passage, query):
    words = {stem(word) for word in query.words if not YEAR.fullmatch(word)}
    title_words = {stem(word) for word in public_terms(passage.title)}
    introduction = next((block.text for block in page.blocks if block.kind == "p"), "")
    return words <= title_words | {stem(word) for word in public_terms(introduction)}


def detail_from_page(page, passage, query):
    paragraphs = [block for block in page.blocks if block.kind == "p" and len(block.text) >= 75]
    if not paragraphs:
        return None
    intro = paragraphs[0]
    sections = {}
    for block in paragraphs[1:]:
        if DETAIL_SECTION.search(block.heading):
            sections.setdefault(block.heading, block.text)
    if passage.aliases != "Wikipedia" or not sections:
        return None
    extract = [intro.text] + [f"**{heading}**\n\n{' '.join(text.split()[:55])}"
                              for heading, text in list(sections.items())[:3]]
    label = "Source se tafseel (English)" if query.roman else "Details from the source"
    return f"**{passage.title}**\n\n{label}\n\n" + "\n\n".join(extract)


def answer_from_pages(query, passages):
    chosen = candidate_pages(query, passages)
    bucket = int(monotonic() // 600)
    futures = [(item, SEARCH_POOL.submit(provider_result, load_page, item, bucket)) for item in chosen]
    if not futures:
        return None
    done, pending = wait([future for _, future in futures], timeout=4)
    for future in pending:
        future.cancel()
    enriched = []
    for item, future in futures:
        if future not in done or not (page := future.result()):
            continue
        date = verified_page_date(page, query) if query.fresh else None
        if query.fresh and not date:
            continue
        title = f"{item.title} ({date})" if date else item.title
        reference = (f"{item.aliases} · {title}", item.url, "")
        matches_topic = page_matches(page, item, query)
        if matches_topic and query.intent == "list" and (examples := list_from_page(page)):
            heading = "Source mein listed examples" if query.roman else "Examples listed by the source"
            examples = rank_list_examples(examples, passages, item.url, query)
            return CurrentAnswer(f"**{heading}**\n\n" + "\n".join(f"- {example}" for example in examples), (reference,))
        if matches_topic and query.detail and (detail := detail_from_page(page, item, query)):
            return CurrentAnswer(detail, (reference,))
        for block in page.blocks[:100]:
            if block.kind == "p" and len(block.text) >= 65:
                text = f"{block.heading}. {block.text}" if block.heading else block.text
                enriched.extend(chunk_page(title, item.url, text, item.aliases))
    return compose(query, enriched)


@lru_cache(maxsize=128)
def news_items(words, start, end, cache_bucket):
    filters = f" after:{start.isoformat()} before:{end.isoformat()}" if start and end else " when:14d"
    params = {"q": " ".join(words) + filters, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    try:
        payload = fetch(NEWS, params)
    except HTTPError as exc:
        if exc.code not in {502, 503, 504} or (exc.headers and exc.headers.get("Retry-After")):
            raise
        payload = fetch(NEWS, params)
    if len(payload) > 256_000 or re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", payload, re.I):
        return ()
    return tuple(ElementTree.fromstring(payload).findall("./channel/item")[:25])


def news_answer(words, roman, year=None, outcome=False):
    current = datetime.now(timezone.utc)
    start = datetime(year, 1, 1, tzinfo=timezone.utc) if year else current - timedelta(days=14)
    end = min(datetime(year + 1, 1, 1, tzinfo=timezone.utc), current + timedelta(hours=1)) if year else current + timedelta(hours=1)
    if start >= end:
        return None
    query = {stem(word) for word in words}
    outcome_words = {"winner", "won", "result", "jeeta", "jeeti"}
    topic = query - outcome_words if outcome else query
    matches = []
    headlines, references = [], []
    seen = set()
    for item in news_items(words, start.date() if year else None, end.date() + timedelta(days=1) if year else None,
                           int(monotonic() // 300)):
        title = (item.findtext("title") or "").strip()
        publisher = (item.findtext("source") or "").strip()
        url = item.findtext("link") or ""
        parsed = urlparse(url)
        if (not title or not publisher or parsed.scheme != "https" or parsed.netloc != "news.google.com"
                or not parsed.path.startswith(("/rss/articles/", "/articles/"))):
            continue
        headline = title.removesuffix(f" - {publisher}")
        headline_words = {stem(word) for word in public_terms(headline)}
        overlap = len(topic & headline_words)
        if headline.casefold() in seen or overlap < max(1, (len(topic) * 2 + 2) // 3):
            continue
        if outcome and (not OUTCOME_HINT.search(headline) or PREVIEW.search(headline) or SIDE_STORY.search(headline)):
            continue
        headline_years = YEAR.findall(headline)
        if year and headline_years and str(year) not in headline_years:
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (ValueError, TypeError):
            continue
        if published.tzinfo is None or not start <= published <= end:
            continue
        seen.add(headline.casefold())
        direct = outcome and bool(DIRECT_OUTCOME.search(headline))
        matches.append((direct, overlap, published, headline, publisher, url))
    # Prioritize recent reporting over a slightly better keyword match from
    # last week. Preserve outcome evidence for explicit winner questions.
    matches.sort(key=lambda item: (item[0], item[2].date(), item[1], item[2]), reverse=True)
    for _, _, published, headline, publisher, url in matches[:3]:
        headlines.append(f"- {headline} ({publisher}, {published.date().isoformat()})")
        references.append((f"{publisher} · {published.date().isoformat()}", url, ""))
    if not headlines:
        return None
    intro = "Is topic par recent headlines" if roman else "Recent headlines on this topic"
    if year:
        intro = f"{year} ki dated coverage" if roman else f"Dated coverage from {year}"
    return CurrentAnswer(f"**{intro}**\n\n" + "\n".join(headlines), tuple(references))


def news_for_query(query):
    words = tuple(word for word in query.words if word != str(query.year))
    if query.outcome:
        words = tuple("winner" if word in {"jeeta", "jeeti", "won"} else word for word in words)
    if not words:
        return None
    recent_window = query.recent and query.year in {None, datetime.now(timezone.utc).year}
    return news_answer(words, query.roman, None if recent_window else query.year, query.outcome)


def direct_answer(search, results):
    if results.official:
        return results.official
    passages = results.passages
    if search.fresh:
        if results.dated:
            return results.dated
        dated_provider_passages = [passage for passage in passages if not passage.aliases.endswith(" via Mwmbl")
                                   or (search.year and not search.recent and str(search.year) in YEAR.findall(passage.text)
                                       and not (search.outcome and PREVIEW.search(passage.text)))]
        return compose(search, dated_provider_passages) or answer_from_pages(search, passages)
    answer = compose(search, passages)
    if search.detail or search.intent == "list" or not answer:
        answer = answer_from_pages(search, passages) or answer
    return answer


def concept_background(search, results):
    """If the framework-specific evidence is missing, identify the narrower claim explicitly."""
    if not search.focus or search.fresh or search.intent != "background" or search.relation:
        return None
    topic = {stem(w) for w in search.focus}
    matches = [p for p in results.passages if p.aliases == "Wikipedia"
               and topic == {stem(w) for w in public_terms(p.title)}]
    concept = replace(search, words=search.focus, focus=())
    if answer := compose(concept, matches):
        label = "Sirf general concept verify hua" if search.roman else "General concept only"
        return replace(answer, text=f"**{label}**\n\n{answer.text}")


def deeper_search(query):
    if (query.fresh or query.intent != "background" or query.relation or len(query.words) < 2
            or os.getenv("ASTER_GENERAL_WEB", "1") != "1"):
        return None
    extended = provider_result(wiki_passages, query.words, query.detail, True)
    if extended:
        return compose(query, extended.passages)


def nearby_spelling(word, candidate, *, transpose_only=False):
    """Accept a single adjacent swap, insertion, deletion or substitution."""
    if not (word.isalpha() and candidate.isalpha()) or min(len(word), len(candidate)) < 4:
        return False
    if abs(len(word) - len(candidate)) > 1 or candidate in FILLER:
        return False
    i = next((i for i, (a, b) in enumerate(zip(word, candidate)) if a != b), min(len(word), len(candidate)))
    if i + 1 < len(word) and word[:i] + word[i:i+2][::-1] + word[i+2:] == candidate:
        return True
    if transpose_only or max(len(word), len(candidate)) < 6:
        return False
    if len(word) == len(candidate):
        return word[i+1:] == candidate[i+1:]
    short, long = sorted((word, candidate), key=len)
    return short[i:] == long[i+1:]


def corrected_topic(words, suggestion, *, transpose_only=False):
    if not isinstance(suggestion, str) or len(suggestion) > 420:
        return None
    proposed = tuple(suggestion.casefold().split())
    if len(proposed) != len(words):
        return None
    changes = [(a, b) for a, b in zip(words, proposed) if a != b]
    if 1 <= len(changes) <= 2 and all(nearby_spelling(a, b, transpose_only=transpose_only) for a, b in changes):
        return proposed
    return None


def recovery_words(job, search, results):
    # Keep versions, dates and short acronyms intact. Never append new terms
    # from a previous turn, a suggested search or an untrusted page.
    if job.history:
        previous = public_question(replace(job, text=job.history[-1][0], history=()))
        if previous:
            swapped = corrected_topic(search.words, " ".join(previous.words), transpose_only=True)
            if swapped:
                return swapped
    if corrected := corrected_topic(search.words, results.suggestion):
        return corrected
    # A title can confirm a transposition even when an index omits suggestions.
    options = set()
    for passage in results.passages:
        title = public_terms(passage.title)
        for start in range(len(title) - len(search.words) + 1):
            part = " ".join(title[start:start+len(search.words)])
            if corrected := corrected_topic(search.words, part, transpose_only=True):
                options.add(corrected)
    if len(options) == 1:
        return options.pop()
    if search.fresh:
        # Only use the encyclopedia as a spell checker for time-sensitive
        # lookups. Evidence must still come through the dated retrieval path.
        topic = tuple(word for word in search.words if not YEAR.fullmatch(word))
        if topic and (result := provider_result(wiki_passages, topic, False)):
            if corrected := corrected_topic(topic, result.suggestion):
                replacements = dict(zip(topic, corrected))
                return tuple(replacements.get(word, word) for word in search.words)
    return None


def web_query(job):
    if os.environ.get("ASTER_LIVE_SOURCES", "1") == "1":
        return public_question(job)
    return None


def live_answer(job, *, search=None, allow_related=True):
    search = search or web_query(job)
    if not search:
        return None
    if answer := reviewed_applications(search):
        return answer
    results = retrieve(search)
    # An index can find the very same typo in a comment or a slide title.
    # Prefer a suggested spelling on zero hits, but preserve exact matches
    # whenever the encyclopedia also found the original spelling.
    preferred = corrected_topic(search.words, results.suggestion) if results.no_hits else None
    if not preferred and (answer := direct_answer(search, results)):
        return answer
    if words := preferred or recovery_words(job, search, results):
        changes = dict(zip(search.words, words))
        retry = replace(search, words=words, focus=tuple(changes.get(w, w) for w in search.focus))
        # One extra round only. A spelling suggestion is never itself evidence.
        retried = retrieve(retry)
        if answer := direct_answer(retry, retried) or deeper_search(retry) or concept_background(retry, retried):
            label = "Search mein yeh spelling use hui" if search.roman else "Searched for"
            return replace(answer, text=f"{label} **{' '.join(words)}**\n\n{answer.text}")
    if preferred and (answer := direct_answer(search, results)):
        return answer
    if not words and (answer := deeper_search(search)):
        return answer
    if answer := concept_background(search, results):
        return answer
    if not search.fresh:
        if answer := compose(search, provider_result(local_passages, search.words) or []):
            return answer
    if allow_related:
        return related_sources(search, results.passages)
