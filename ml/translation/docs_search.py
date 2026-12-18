"""Search publisher indexes and read matching documentation on the same origin."""
import re
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from html import unescape
from http.client import HTTPException
from urllib.parse import urlencode, urljoin, urlsplit

from .freshness import CurrentAnswer
from .web_pages import parse_page, public_host, read_https, robots_rules

# Discovery URLs only. Topics and the pages that explain them come from the
# publishers, including new entries added after the application was installed.
INDEXES = {
    "laravel": "https://laravel.com/llms/search",
    "django": "https://docs.djangoproject.com/en/stable/contents/",
    "fastapi": "https://fastapi.tiangolo.com/",
    "flask": "https://flask.palletsprojects.com/en/stable/",
    "python": "https://docs.python.org/3/library/index.html",
    "react": "https://react.dev/llms.txt",
    "nextjs": "https://nextjs.org/docs/llms.txt",
    "vue": "https://vuejs.org/guide/introduction.html",
    "nodejs": "https://nodejs.org/api/",
    "postgresql": "https://www.postgresql.org/docs/current/index.html",
    "numpy": "https://numpy.org/doc/stable/reference/routines.html",
    "pytorch": "https://docs.pytorch.org/docs/stable/index.html",
}
NAMES = {"django": "Django", "fastapi": "FastAPI", "nextjs": "Next.js", "nodejs": "Node.js",
         "postgresql": "PostgreSQL", "numpy": "NumPy", "pytorch": "PyTorch"}
READERS = ThreadPoolExecutor(4, thread_name_prefix="aster-docs")
LINK = re.compile(r'<a\b[^>]*?href=["\x27]([^"\x27]+)["\x27][^>]*>(.*?)</a>', re.I | re.S)
MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
TERM = re.compile(r"[a-z0-9]+")
DEFINITION = re.compile(r"\b(?:is|are|lets?|provides?|allows?|means?|refers? to|enables?|uses?|manages?|handles?)\b", re.I)


def scope(query):
    if query.fresh or query.relation or query.intent != "background":
        return None
    products = set(query.words + query.context).intersection(INDEXES)
    if len(products) != 1:
        return None
    product = products.pop()
    topic = tuple(w for w in query.words if w != product)
    if not topic or len(topic) > 6 or any(not w.isalpha() for w in topic):
        return None
    return product, topic


@lru_cache(maxsize=96)
def document(url, bucket):
    host = public_host(url)[1]
    if not robots_rules(host, bucket).can_fetch("AsterAI", url):
        raise ValueError("Document unavailable")
    status, text = read_https(url, 1_250_000, ("text/html", "text/markdown", "text/plain"), redirect_bucket=bucket)
    if status != 200 or not text:
        raise ValueError("Document unavailable")
    return text


def plain(text):
    text = MARKDOWN_LINK.sub(r"\1", text)
    return " ".join(unescape(re.sub(r"<[^>]+>|[*_\x60]", "", text)).split())


def links(index):
    for href, title in LINK.findall(index):
        yield plain(title), unescape(href)
    yield from MARKDOWN_LINK.findall(index)


def terms(text):
    return TERM.findall(text.casefold())


def match(topic, tokens, nearby):
    """Require every concept term. Only accept an unambiguous single typo."""
    vocabulary = set(tokens)
    missing = set(topic) - vocabulary
    if not missing:
        return topic
    if len(missing) != 1:
        return None
    word = missing.pop()
    options = {w for w in vocabulary if w not in topic and nearby(word, w)}
    if len(options) == 1:
        replacement = options.pop()
        return tuple(replacement if w == word else w for w in topic)


def candidates(product, topic, bucket, nearby):
    base = INDEXES[product]
    search = product == "laravel"
    url = base + "?" + urlencode({"q": " ".join(topic)}) if search else base
    index = document(url, bucket)
    ranked = {}
    for title, path in links(index):
        if path.startswith("#"):
            continue
        target = urljoin(base, path).split("#")[0]
        if not target or target == base or len(target) > 400 or target in ranked:
            continue
        parsed = urlsplit(target)
        if parsed.netloc != urlsplit(base).netloc or parsed.scheme != "https" or parsed.query:
            continue
        if search:
            if not re.fullmatch(r"/php/docs/[\w-]+\.md", parsed.path):
                continue
        elif not match(topic, terms(title + " " + parsed.path.rstrip("/").split("/")[-1]), nearby):
            continue
        score = (terms(title) == list(topic), len(set(terms(title)) & set(topic)), -len(ranked))
        ranked[target] = (score, title[:100])
        if search and len(ranked) == 4:
            break
    ordered = sorted(ranked, key=lambda u: ranked[u][0], reverse=True)
    return [(url, ranked[url][1]) for url in ordered[:4 if search else 3]]


def paragraphs(text):
    if text.lstrip().startswith("<"):
        return [b.text for b in parse_page(text).blocks if b.kind == "p"]
    text = re.sub(r"(?ms)^~~~.*?^~~~|^\x60{3}.*?^\x60{3}", "", text)
    return [plain(p) for p in re.split(r"\n\s*\n", text.strip()) if not p.lstrip().startswith(("#", "-", ">", "|"))]


def read_match(url, title, topic, bucket, nearby):
    try:
        text = document(url, bucket)
        # Some large Markdown manuals are tables of contents. Follow one
        # section on the same publisher, never an arbitrary embedded URL.
        if url.startswith("https://laravel.com/php/docs/") and "/sections/" in text:
            prefix = urlsplit(url).path.removesuffix(".md") + "/sections/"
            for _, path in links(text):
                if re.fullmatch(re.escape(prefix) + r"[\w-]+\.md", path):
                    url = urljoin(url, path)
                    text = document(url, bucket)
                    break
        rows = paragraphs(text)
    except (OSError, HTTPException, ValueError):
        return None
    best = None
    for i, row in enumerate(rows[:250]):
        if not 45 <= len(row) <= 1200:
            continue
        tokens = terms(row)
        corrected = match(topic, tokens, nearby)
        if not corrected:
            continue
        if row.endswith(":"):
            row = row[:-1] + "."
        phrase = " ".join(corrected)
        pos = " ".join(tokens).find(phrase)
        score = (corrected == topic, pos >= 0, i < 4, bool(DEFINITION.search(row)), pos == 0,
                 len(set(terms(title)) & set(corrected)), -i)
        if best is None or score > best[0]:
            best = score, corrected, row, rows[i+1:i+3], title, url
    return best


def glossary_answer(product, topic, bucket):
    if product not in {"python", "postgresql"}:
        return None
    url = ("https://docs.python.org/3/glossary.html" if product == "python"
           else "https://www.postgresql.org/docs/current/glossary.html")
    text = document(url, bucket)
    for entry in re.finditer(r"<dt\b([^>]*)>(.*?)</dt>\s*<dd\b[^>]*>(.*?)</dd>", text, re.S):
        title = plain(entry[2]).rstrip("¶").strip()
        if [w.removesuffix("s") for w in terms(title)] != [w.removesuffix("s") for w in topic]:
            continue
        rows = paragraphs("<dl>" + entry[3] + "</dl>")
        if rows and len(rows[0]) >= 35:
            if fragment := re.search(r'id="([\w-]+)"', entry[1]):
                url += "#" + fragment[1]
            return CurrentAnswer(f"**{title}**\n\n{rows[0]}", ((f"{product.title()} · Glossary", url, ""),))


def documentation_answer(query, product, topic, bucket, nearby):
    pages = candidates(product, topic, bucket, nearby)
    jobs = [READERS.submit(read_match, url, title, topic, bucket, nearby) for url, title in pages]
    done, pending = wait(jobs, timeout=2.8)
    for job in pending:
        job.cancel()
    results = [result for job in jobs if job in done and (result := job.result())]
    if not results:
        return glossary_answer(product, topic, bucket)
    _, corrected, row, more, title, url = max(results, key=lambda r: r[0])
    if query.detail:
        row += "".join("\n\n" + p for p in more if 50 <= len(p) <= 500)
    if corrected != topic:
        label = "Search mein yeh spelling use hui" if query.roman else "Searched for"
        row = f"{label} **{' '.join(corrected)}**\n\n{row}"
    name = NAMES.get(product, product.title())
    return CurrentAnswer(row, ((f"{name} · {title}", url, ""),))
