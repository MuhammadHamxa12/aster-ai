"""An Aster decoder Transformer with an explicit UTF-8 byte vocabulary."""

from pathlib import Path

import numpy as np

from .prompt import TranslationRequest, WritingRequest
from .train_cpu_demo import CharacterTransformer, softmax


CHECKPOINT = Path(__file__).resolve().parent / "artifacts" / "aster-scratch" / "weights.npz"
FORMAT_VERSION = 1
BEGIN, END, USER, ASSISTANT, REFERENCE, BYTE_OFFSET = range(6)
VOCABULARY = BYTE_OFFSET + 256
CONTEXT = 320
MAX_CONTEXT = 2048
WIDTH = 64
MAX_GENERATED = 160
REPLY_RESERVE = 96
MIN_TOKEN_CONFIDENCE = 0.55


def byte_tokens(text):
    return [value + BYTE_OFFSET for value in text.encode("utf-8")]


def question(job):
    if isinstance(job, TranslationRequest):
        job = job.as_writing_request(auto_source=True)
    elif (translation := job.explicit_translation()):
        job = WritingRequest(translation.as_writing_request(auto_source=True).text, job.history)
    return job


def prompt_tokens(job, max_tokens=CONTEXT - 1):
    job = question(job)
    current = [USER, *byte_tokens(job.text), ASSISTANT]
    if len(current) + 1 > max_tokens:
        raise ValueError(f"The scratch model accepts up to {max_tokens - 3} UTF-8 bytes in a message.")
    remaining = max_tokens - 1 - len(current)
    history = []
    for user, assistant in reversed(job.history):
        turn = [USER, *byte_tokens(user), ASSISTANT, *byte_tokens(assistant), END]
        if len(turn) > remaining:
            break
        history[:0] = turn
        remaining -= len(turn)
    reference = []
    if job.references and remaining > 1:
        text = job.references[0][2]
        # Drop a partial UTF-8 character if the context budget ends inside it.
        text = text.encode("utf-8")[:remaining - 1].decode("utf-8", errors="ignore")
        reference = [REFERENCE, *byte_tokens(text)]
    return [BEGIN, *reference, *history, *current]


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as saved:
        if saved["format_version"].item() != FORMAT_VERSION:
            raise ValueError("Unsupported scratch checkpoint format.")
        shape = saved["position"].shape
        if len(shape) != 2:
            raise ValueError("Invalid scratch positional weights.")
        context = shape[0]
        if not REPLY_RESERVE + 4 <= context <= MAX_CONTEXT:
            raise ValueError("Scratch checkpoint context is out of range.")
        model = CharacterTransformer(VOCABULARY, context, np.random.default_rng(0), width=WIDTH)
        for name, expected in model.weights.items():
            value = saved[name]
            if value.shape != expected.shape or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid scratch parameter: {name}.")
            value.setflags(write=False)
            model.weights[name] = value
    return model


def generate(model, tokens, limit=MAX_GENERATED):
    result = []
    log_probabilities = []
    for _ in range(min(limit, len(model.weights["position"]) - len(tokens))):
        logits, _ = model.forward(np.asarray(tokens + result))
        scores = logits[-1].copy()
        scores[[BEGIN, USER, ASSISTANT, REFERENCE]] = -np.inf
        next_token = int(scores.argmax())
        log_probabilities.append(np.log(softmax(scores)[next_token]))
        if next_token == END:
            if np.exp(np.mean(log_probabilities)) < MIN_TOKEN_CONFIDENCE:
                return ""
            try:
                return bytes(token - BYTE_OFFSET for token in result).decode("utf-8").strip()
            except UnicodeDecodeError:
                return ""
        result.append(next_token)
        if len(result) >= 24 and result[-8:] == result[-16:-8] == result[-24:-16]:
            break
    return ""
