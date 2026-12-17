"""Ground stable questions in a public snapshot. Never store prompts or live results."""
import logging
import os
import re
import sqlite3
from dataclasses import replace

from .embeddings import words
from .freshness import CurrentAnswer
from .knowledge import DEFINITION_PREFIX, DEFINITION_SUFFIX, ROADMAP
from .live_sources import USAGE_CUES, public_question, supports_relation
from .runtime import ModelError, TransformersRuntime
from .vector_db import database_path, search

logger = logging.getLogger(__name__)


def evidence(query, passages, *, definition=False):
    """Require coverage of the question in text, not just a high vector score."""
    topic = words(" ".join(query.words))
    wanted = set(topic)
    if not wanted:
        return ()
    context = set(words(" ".join(query.context)))
    ranked = []
    for rank, passage in enumerate(passages):
        title = set(words(passage.title + " " + passage.aliases))
        body = set(words(passage.text))
        if context and not context & (body | title):
            continue
        if len(wanted) == 1 and not wanted <= title:
            continue
        if not wanted <= body | title or len(wanted & body) < max(1, len(wanted)*.6):
            continue
        sentences = re.split(r"(?<=[.!?۔])\s+", passage.text)
        scores = []
        for sentence in sentences:
            tokens = words(sentence)
            # A mention in a list of unrelated things is not a definition.
            # Require a matching title or a contiguous subject with a predicate.
            if query.relation:
                if not supports_relation(query, sentence):
                    scores.append(0)
                    continue
            elif definition and not wanted <= title:
                phrase = " ".join(topic)
                text = " ".join(tokens)
                if not text.startswith(phrase + " "):
                    scores.append(0)
                    continue
            scores.append(len(wanted & set(tokens)))
        index = max(range(len(scores)), key=scores.__getitem__)
        if scores[index] < max(1, len(wanted)*.55):
            continue
        if query.intent == "applications" and not USAGE_CUES.search(passage.text):
            continue
        if query.intent == "list" and not re.search(r"\b(?:include|including|examples|such as|types)\b", passage.text, re.I):
            continue
        excerpt = " ".join(sentences[max(0, index-1 if query.detail else index):index+(4 if query.detail else 2)])
        if query.roman and passage.roman_urdu:
            excerpt = passage.roman_urdu
        score = scores[index] + len(title & wanted)/len(wanted) - rank * .08
        ranked.append((score, passage.title, passage.url, excerpt))
    sources = {}
    for _, title, url, excerpt in sorted(ranked, reverse=True):
        sources.setdefault(url, (title, url, excerpt))
        if len(sources) == (2 if query.detail else 1):
            break
    return tuple(sources.values())


def local_answer(job, runtime):
    if os.environ.get("ASTER_VECTOR_SEARCH", "1") != "1":
        return None
    query = public_question(job)
    if not query or query.fresh or query.intent == "release":
        return None
    try:
        rows = search(database_path(), " ".join((*query.words, *query.context)))
    except (OSError, sqlite3.Error, ValueError, ImportError, AttributeError):
        logger.warning("Vector lookup unavailable. Check sqlite-vec and rebuild the snapshot.", exc_info=True)
        return None
    message = job.text.casefold().strip(" ?!.")
    definition = query.intent == "background" and bool(
        DEFINITION_PREFIX.match(message) or DEFINITION_SUFFIX.search(message)
    )
    sources = evidence(query, rows, definition=definition)
    if not sources:
        return None
    # The tiny default decoder cannot reliably paraphrase passages. An operator
    # with a stronger local checkpoint can choose generative RAG explicitly.
    if isinstance(runtime, TransformersRuntime) and os.getenv("ASTER_RAG_GENERATE") == "1":
        try:
            return CurrentAnswer(runtime.translate(replace(job, references=sources)), sources)
        except ModelError:
            logger.warning("Generation unavailable. Returning source text.")
    return CurrentAnswer("\n\n".join(text for _, _, text in sources), sources)


def unavailable_current(job):
    """Never let a failed live lookup turn into a date claim from old weights."""
    query = public_question(job)
    if not query or not query.fresh or ROADMAP.search(job.text):
        return None
    offline = os.getenv("ASTER_LIVE_SOURCES", "1") != "1"
    if query.roman:
        return CurrentAnswer("Live lookup band hai. Taza maloomat verify nahi ho saki." if offline else
                             "Live sources se is waqt is sawal ka taza jawab verify nahi ho saka.")
    return CurrentAnswer("Live lookup is disabled. I cannot confirm current information." if offline else
                         "Live sources did not confirm a current answer for this question.")
