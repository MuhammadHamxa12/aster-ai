"""Retrieve public reference passages for general questions."""

import json
import logging
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from .freshness import CurrentAnswer, HISTORY, RELEASE, ROMAN_URDU, needs_freshness

ARTIFACTS = Path(__file__).parent / "artifacts"
RANKER = ARTIFACTS / "knowledge" / "ranker.json"
CORPUS = ARTIFACTS / "squad-dev-v1.1.json"
NOTES = Path(__file__).with_name("reference_notes.json")
STUDY_GUIDES = Path(__file__).with_name("study_guides.json")
STUDY_LESSONS = Path(__file__).with_name("study_lessons.json")
logger = logging.getLogger(__name__)
WORD = re.compile(r"\bv?\d+(?:\.\d+){1,3}\b|[^\W_]+", re.I)
QUESTION = re.compile(
    r"\?|\b(?:what|why|how|when|who|where|which|explain|define|describe|"
    r"kia|kya|kyun|kaise|kesy|samjhao|batao|बताओ|بتائیں|کیا)\b", re.IGNORECASE,
)
STOP = set(
    "a an the to of on in for or is are was were be being been by as and at with from "
    "it this that these those what how who where why when which do does did can could "
    "please me i we you they his her our their explain define describe examples "
    "kia kya ha hai hain he ka ke ki kaise kesy samjhao batao konsa knsa chal rha raha".split(),
)

VERSION_QUERY = re.compile(r"\bv?\d+(?:\.\d+){1,3}\b", re.I)
DEFINITION_PREFIX = re.compile(r"^(?:what (?:is|are) (?:a |an |the )?|define |explain |describe |tell me about )")
DEFINITION_SUFFIX = re.compile(r" (?:kia|kya|kiya)(?: (?:ha|hai|hain|he|hota hai|hoti hai))?$")
ROADMAP = re.compile(r"\b(?:road\s*maps?|study\s+plans?|learning\s+paths?|curriculum|syllabus)\b", re.I)
DEEP_LEARNING = re.compile(r"\bdeep[\s-]+(?:learning|learnign)\b", re.I)
ROADMAP_FOLLOWUP = re.compile(
    r"(?:aur\s+|and\s+)?(?:(?:is\s*ka|its|the)\s+)?(?:road\s*map|study plan|learning path)"
    r"(?:\s+(?:batao|btao|please|dikhao))?[.!?]*", re.I,
)
ROADMAP_OTHER_TASK = re.compile(
    r"^(?:please\s+)?(?:translate|convert|rewrite|summari[sz]e|compare|review|critique|write (?:a poem|a story|an email))\b", re.I,
)
LESSON_DETAIL = re.compile(r"\b(?:examples?|formulas?|formulae|misal|misaal)\b", re.I)
DETAIL_FOLLOWUP = re.compile(
    r"(?:please\s+)?(?:aur\s+|and\s+)?(?:"
    r"(?:in|more)\s+(?:detail|details)|(?:detail|deatil|details)\s+(?:ma|mein|me|main)\s+(?:explain|batao|btao|samjhao)(?:\s+(?:kro|karo|sab|please))*|"
    r"(?:explain|describe)\s+(?:it\s+|that\s+|everything\s+|this\s+)?(?:in\s+)?(?:more\s+)?detail|"
    r"(?:tell|show)\s+me\s+more|elaborate)[.!?\s]*", re.I,
)
FOUNDATIONS_FOLLOWUP = re.compile(r"\b(?:foundations?|first (?:point|section)|pehl[aei] (?:point|section))\b", re.I)
LESSON_FILLER = re.compile(
    r"\b(?:a|an|the|of|for|in|with|and|worked|show|give|me|explain|examples?|formulas?|formulae|"
    r"how|to|calculate|ka|ke|ki|k|aur|sath|saath|misal|misaal|batao|btao|samjhao|please)\b"
)


@dataclass(frozen=True)
class Passage:
    title: str
    text: str
    url: str
    aliases: str = ""
    definition_terms: tuple[str, ...] = ()
    roman_urdu: str = ""
    applications: tuple[str, ...] = ()
    roman_applications: tuple[str, ...] = ()


@lru_cache(maxsize=1)
def reference_notes():
    return [Passage(**row) for row in json.loads(NOTES.read_text(encoding="utf-8"))]


@lru_cache(maxsize=1)
def study_guides():
    return json.loads(STUDY_GUIDES.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def study_lessons():
    return json.loads(STUDY_LESSONS.read_text(encoding="utf-8"))


def language_is_roman(text):
    return bool(ROMAN_URDU.search(text) or re.search(r"\b(?:yai|yeh|sab|sath|saath|kxh|karo|kro|btao|samjhao|khabrein)\b", text, re.I))


def detail_context(job):
    return next((turn for turn in reversed(job.history) if not DETAIL_FOLLOWUP.fullmatch(turn[0].strip())), None)


def lesson_answer(job):
    lesson = study_lessons()
    detail = bool(DETAIL_FOLLOWUP.fullmatch(job.text.strip()))
    if detail:
        prefix = f"## {lesson['title']}\n"
        previous = job.history[-1] if job.history else None
        if previous and not previous[1].startswith(prefix):
            previous = detail_context(job)
        if not previous or not previous[1].startswith(prefix):
            return None
        text = previous[0]
        headings = set(previous[1].splitlines())
        topics = [topic for topic in lesson["topics"] if f"### {topic['title']}" in headings]
    else:
        text = job.text
        if not LESSON_DETAIL.search(text) or ROADMAP_OTHER_TASK.match(text.strip()) or job.explicit_translation():
            return None
        words = " " + " ".join(WORD.findall(text.casefold())) + " "
        topics = [topic for topic in lesson["topics"] if any(f" {term} " in words for term in topic["terms"])]
        if len(topics) == 1:
            subject = " ".join(LESSON_FILLER.sub("", words).split())
            if subject not in topics[0]["terms"]:
                return None
        if not topics and FOUNDATIONS_FOLLOWUP.search(text) and job.history and DEEP_LEARNING.search(job.history[-1][0]):
            topics = lesson["topics"]
    if not topics:
        return None
    roman = language_is_roman(job.text) or language_is_roman(text)
    language = "roman_urdu" if roman else "english"
    sections = [f"### {topic['title']}\n\n{topic[language]}" for topic in topics]
    if detail:
        sections = [f"{section}\n\n{topic['details'][language]}" for section, topic in zip(sections, topics)]
    references = tuple((title, url, "") for title, url in lesson["sources"])
    return CurrentAnswer(f"## {lesson['title']}\n\n" + "\n\n".join(sections), references)


def roadmap_answer(job):
    text = job.text.strip()
    if not ROADMAP.search(text) or ROADMAP_OTHER_TASK.match(text) or RELEASE.search(text) or job.explicit_translation():
        return None
    subject = text
    if ROADMAP_FOLLOWUP.fullmatch(text) and job.history:
        subject = job.history[-1][0]
    if not DEEP_LEARNING.search(subject):
        return None
    guide = study_guides()["deep_learning"]
    roman = ROMAN_URDU.search(text) or re.search(r"\b(?:btao|iska|samjhao)\b", text, re.I)
    if subject != text and not roman:
        roman = ROMAN_URDU.search(subject)
    sections = guide["roman_urdu" if roman else "english"]
    body = "\n\n".join(f"{number}. {section}" for number, section in enumerate(sections, 1))
    references = tuple((title, url, "") for title, url in guide["sources"])
    return CurrentAnswer(f"## {guide['title']}\n\n{body}", references)


def definition_answer(job):
    if job.explicit_translation() or len(job.text) > 120 or "\n" in job.text:
        return None
    subject = " ".join(WORD.findall(job.text.casefold()))
    subject = DEFINITION_PREFIX.sub("", subject)
    subject, roman = DEFINITION_SUFFIX.subn("", subject)
    words = subject.split()
    matches = [
        note for note in reference_notes()
        if any(definition_matches(words, term.split()) for term in note.definition_terms)
    ]
    if len(matches) == 1:
        note = matches[0]
        answer = note.roman_urdu if roman and note.roman_urdu else note.text
        return CurrentAnswer(answer, ((note.title, note.url, note.text),))
    return None


def definition_matches(words, term):
    if len(words) != len(term):
        return False
    differences = [(word, expected) for word, expected in zip(words, term) if word != expected]
    if not differences:
        return True
    if len(differences) != 1:
        return False
    word, expected = differences[0]
    return len(expected) >= 6 and SequenceMatcher(None, word, expected).ratio() >= 0.87


def terms(text):
    return [
        token.removeprefix("v") if VERSION_QUERY.fullmatch(token) else token
        for token in WORD.findall(text.casefold())
        if len(token) > 1 and token not in STOP
    ]


def pairs(words):
    return set(zip(words, words[1:]))


def squad_articles(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["data"]


def squad_examples(articles):
    passages, questions = [], []
    for article in articles:
        title = article["title"]
        url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_")
        for paragraph in article["paragraphs"]:
            position = len(passages)
            passages.append(Passage(title.replace("_", " "), paragraph["context"], paragraph.get("source_url", url)))
            questions.extend((qa["question"], position) for qa in paragraph["qas"] if qa.get("answers"))
    return passages, questions


def release_articles(path):
    groups = defaultdict(list)
    for row in json.loads(path.read_text(encoding="utf-8"))["records"]:
        name, version = row["package"], row["version"]
        date = row["published_at"][:10]
        value = f"{name} version {version} was published on {date}."
        groups[name].append({
            "context": value,
            "source_url": row["url"],
            "qas": [
                {"question": question, "answers": [{"text": date}]}
                for question in (
                    f"When was {name} version {version} released?",
                    f"Publication date of {name} release v{version}",
                    f"{name} {version} kis date ko release hua?",
                )
            ],
        })
    return [{"title": title, "paragraphs": paragraphs} for title, paragraphs in sorted(groups.items())]


class PassageIndex:
    def __init__(self, passages):
        self.passages = passages
        self.postings = defaultdict(list)
        self.documents = []
        for position, passage in enumerate(passages):
            words = terms(passage.text)
            title = set(terms(passage.title + " " + passage.aliases))
            counts = Counter(words)
            sentences = [set(terms(sentence)) for sentence in re.split(r"[.!?]\s+", passage.text)]
            self.documents.append((counts, title, pairs(words), sentences))
            for word in counts.keys() | title:
                self.postings[word].append(position)
        size = len(passages)
        self.idf = {word: math.log(1 + (size + 1) / (len(ids) + 1)) for word, ids in self.postings.items()}

    def candidates(self, query, limit=12, include=None):
        words = terms(query)
        if not words:
            return []
        unique = set(words)
        scores = defaultdict(float)
        for word in sorted(unique):
            weight = self.idf.get(word, 1)
            for position in self.postings.get(word, ()):
                counts, title, _, _ = self.documents[position]
                scores[position] += weight * (1 + 0.2 * math.log1p(counts[word]) + 0.4 * (word in title))
        top = sorted(scores, key=lambda position: (-scores[position], position))[:limit]
        if include is not None and include not in top:
            top.append(include)
        weights = {word: self.idf.get(word, 1) for word in unique}
        total = sum(weights.values())
        query_pairs = pairs(words)

        def share(matches):
            return sum(weights[word] for word in matches) / total

        found = []
        for position in top:
            counts, title, bigrams, sentences = self.documents[position]
            matches = unique.intersection(counts.keys() | title)
            features = (
                share(matches),
                share(unique & title),
                len(query_pairs & bigrams) / max(1, len(query_pairs)),
                max((share(unique & sentence) for sentence in sentences), default=0),
                sum(math.log1p(counts[word]) for word in matches) / (1 + len(unique)),
                share(matches) / math.sqrt(max(1, len(counts) / 90)),
            )
            found.append((position, features, len(matches)))
        return found


@lru_cache(maxsize=1)
def load_knowledge():
    corpus = Path(os.environ.get("TARJUMA_KNOWLEDGE_CORPUS", CORPUS))
    model = Path(os.environ.get("TARJUMA_KNOWLEDGE_RANKER", RANKER))
    passages = list(reference_notes())
    if corpus.is_file():
        try:
            passages.extend(squad_examples(squad_articles(corpus))[0])
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Could not load the optional Tarjuma reference corpus.")
    if HISTORY.is_file():
        try:
            passages.extend(squad_examples(release_articles(HISTORY))[0])
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Could not load the optional Tarjuma release history.")
    weights = None
    if model.is_file():
        try:
            values = json.loads(model.read_text(encoding="utf-8"))["weights"]
            if len(values) == 6 and all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                weights = values
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("Could not load the optional Tarjuma passage ranker.")
    return PassageIndex(passages), weights


def ground_question(job):
    if job.explicit_translation() or needs_freshness(job.text) or not QUESTION.search(job.text) or len(job.text) > 600:
        return job
    index, weights = load_knowledge()
    requested = {version.lower().removeprefix("v") for version in VERSION_QUERY.findall(job.text)}
    query_size = len(set(terms(job.text)))
    candidates = index.candidates(job.text)
    if weights:
        candidates.sort(key=lambda row: sum(weight * value for weight, value in zip(weights, row[1])), reverse=True)
    for position, features, count in candidates:
        if count >= 2 and count >= query_size * 0.65 and features[0] >= 0.68 and (features[2] > 0 or features[3] >= 0.55):
            passage = index.passages[position]
            if requested:
                found = {version.lower().removeprefix("v") for version in VERSION_QUERY.findall(passage.text)}
                if not requested.issubset(found):
                    continue
            if "/releases/tag/" in passage.url and not requested:
                continue
            text = passage.text
            if len(text) > 1400:
                words = set(terms(job.text))
                sentences = re.split(r"(?<=[.!?])\s+", text)
                best = max(range(len(sentences)), key=lambda position: len(words.intersection(terms(sentences[position]))))
                text = " ".join(sentences[max(0, best - 1):best + 3])
            return replace(job, references=((passage.title, passage.url, text[:1400]),))
    return job
