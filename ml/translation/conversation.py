"""Prepare Ollama chat turns identically for streamed and JSON clients."""
import re
from dataclasses import replace

from .freshness import current_answer, needs_freshness
from .knowledge import ground_question
from .live_sources import (
    PRIVATE_OR_TASK, direct_answer, live_answer, public_terms, retrieve, web_query,
)
from .rag import local_answer, unavailable_current
from .release_notes import release_notes_answer
from .runtime import ModelError


LOCAL_TASK = re.compile(
    r"^\s*(?:please\s+)?(?:make (?:it|this)|rephrase|proofread|compose|generate|translate|summari[sz]e|"
    r"continue|shorten|edit|calculate|debug|format|fix|draft|write|rewrite|convert)\b|"
    r"\b(?:access token|secret|passcode|otp|credit card|my (?:name|email|address|account|order))\b|"
    r"\b(?:translate|tarjuma|rewrite|likh do|likh kar do|likh k do)\b|[{}\x60]|\d{8,}", re.I,
)
OUTPUT_STYLE = re.compile(
    r"(?:[?.,!]\s*|\s+)(?:please\s+)?(?:short answer(?: do)?|(?:answer|explain|reply)?\s*in "
    r"(?:one|two|three|\d+) (?:short )?(?:sentences?|lines?|words?)|"
    r"(?:sirf )?\d+ lines? (?:mein|ma|main) (?:batao|btao|samjhao))\s*[.?!]*$", re.I,
)
ARITHMETIC = re.compile(
    r"\b(?:average|mean|sum|total|multiply|divide|percentage|probability|chance|solve|hisab|hisaab)\b"
    r"|\d\s*[+*/×÷-]\s*\d", re.I,
)


def model_only(job):
    text = job.text
    if job.explicit_translation() or LOCAL_TASK.search(text) or PRIVATE_OR_TASK.search(text):
        return True
    return (bool(ARITHMETIC.search(text)) and len(re.findall(r"\b\d+(?:\.\d+)?\b", text)) >= 2
            and not needs_freshness(text) and not re.search(r"\b(?:19|20)\d\d\b", text))


def public_chat_query(job):
    if model_only(job):
        return None
    return web_query(replace(job, text=OUTPUT_STYLE.sub("", job.text.strip())))


def refine_query(query, runtime):
    """The local planner sees only public terms. Its output can only select search terms."""
    if not runtime.is_local or query.relation or len(query.words) < 2:
        return None
    try:
        proposed = runtime.search_terms(" ".join(query.words))
    except ModelError:
        return None
    # Some models return a comma-separated list of alternatives. Consider
    # only the first query and validate it before any network request.
    proposed = re.split(r"[,\n;]", proposed, maxsplit=1)[0].strip().strip('"')
    if not re.fullmatch(r"[\w .-]{2,110}", proposed) or re.search(r"[a-z]\.[a-z]", proposed, re.I):
        return None
    words = tuple(dict.fromkeys(public_terms(proposed)))
    if not 1 <= len(words) <= 8 or set(words) == set(query.words):
        return None
    # Require original subject overlap. Never change numerical constraints,
    # accept a URL or let the model alter the time window or query intent.
    anchors = {w for w in query.words if w.isalpha() and len(w) >= 3}

    def numbers(values):
        return {w for w in values if any(c.isdigit() for c in w)}

    if not anchors.intersection(words) or numbers(words) != numbers(query.words):
        return None
    return replace(query, words=words, focus=())


def prepare_ollama(job, runtime):
    """Return either a direct verified response or a job for the generator."""
    if model_only(job):
        return None, job
    if answer := release_notes_answer(job):
        return answer, job
    current = current_answer(job)
    if current and current.references:
        return current, job
    query = public_chat_query(job)
    evidence = None
    if query:
        evidence = live_answer(job, search=query, allow_related=False)
        if not evidence and (refined := refine_query(query, runtime)):
            evidence = direct_answer(refined, retrieve(refined))
    if current or (query and query.fresh):
        # A current figure or date must never come from the decoder's memory.
        return evidence or current or unavailable_current(job), job
    if unavailable := unavailable_current(job):
        return unavailable, job
    if not evidence:
        evidence = local_answer(job, runtime)
    if evidence and evidence.references:
        # Live extracts often have a single rendered body and empty passage
        # fields. Include that evidence once, retaining the source links.
        refs = tuple((title, url, (text or (evidence.text if i == 0 else ""))[:2400])
                     for i, (title, url, text) in enumerate(evidence.references))
        return None, replace(job, references=refs)
    # Ordinary knowledge, writing and conversation still have the full chat
    # model available when neither retrieval layer found useful evidence.
    return None, ground_question(job)
