import json
import unicodedata
from dataclasses import dataclass

from .prompt import MAX_TEXT_LENGTH, TranslationRequest, WritingRequest


@dataclass(frozen=True)
class Example:
    request: TranslationRequest | WritingRequest
    reference: str
    location: str
    task: str = "translation"

    @property
    def direction(self):
        if isinstance(self.request, TranslationRequest):
            return f"{self.request.source_language} → {self.request.target_language}"
        return None

    def writing_request(self, *, auto_source=False):
        if isinstance(self.request, TranslationRequest):
            return self.request.as_writing_request(auto_source=auto_source)
        return self.request

    def split_texts(self):
        yield self.request.text
        yield self.reference
        if isinstance(self.request, WritingRequest):
            for user, assistant in self.request.history:
                yield user
                yield assistant


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def read_examples(path):
    examples = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
                if isinstance(row, dict) and "message" in row:
                    job = WritingRequest.from_mapping(row)
                    task = row.get("task")
                    if task not in ("translation", "grammar", "rewrite", "clarify"):
                        raise ValueError("Task must be translation, grammar, rewrite or clarify.")
                    reference = row.get("response")
                    key = (normalized(job.text), job.history)
                else:
                    job = TranslationRequest.from_mapping(row)
                    if not job.source_language:
                        raise ValueError("Source language is required for structured translation rows.")
                    task = "translation"
                    reference = row.get("translation")
                    key = (normalized(job.text), normalized(job.source_language), normalized(job.target_language))
                if not isinstance(reference, str) or not reference.strip():
                    raise ValueError("A reference response is required.")
                if len(reference) > MAX_TEXT_LENGTH:
                    raise ValueError("Reference response exceeds the character limit.")
                reference.encode("utf-8")
                if key in seen:
                    raise ValueError("Duplicate request.")
                seen.add(key)
                examples.append(Example(job, reference.strip(), location, task))
            except ValueError as exc:
                raise ValueError(f"{location}: {exc}") from exc
    if not examples:
        raise ValueError(f"{path}: no examples found.")
    return examples


def load_splits(data_dir):
    splits = {}
    ownership = {}
    for split in ("train", "validation", "test"):
        examples = read_examples(data_dir / f"{split}.jsonl")
        for example in examples:
            for text in example.split_texts():
                key = normalized(text)
                previous = ownership.setdefault(key, split)
                if previous != split:
                    raise ValueError(f"{example.location}: text also occurs in the {previous} split.")
        splits[split] = examples
    return splits
