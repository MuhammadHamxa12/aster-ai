"""Build a small, local, reproducible Hugging Face dataset. No chat logs."""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from ..data import load_splits, normalized
from ..knowledge import CORPUS, reference_notes, squad_articles
from ..prompt import WritingRequest, message_text
from ..train_ranker import article_splits

ROOT = Path(__file__).resolve().parents[1]
SPECIAL = ["<pad>", "<s>", "</s>", "<unk>", "<mask>", "<user>", "<assistant>", "<system>", "<extra_id_0>"]
TEMPLATE = ("{{ bos_token }}{% for m in messages %}{{ '<' + m['role'] + '>' + m['content'] + eos_token }}"
            "{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}")


def clean(text):
    """Basic redaction for reviewed prose. Never assume all PII has been removed."""
    text = re.sub(r"</?(?:p|div|br|html|body|span)\b[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "<EMAIL>", text)
    text = re.sub(r"\border\s+#?\d+\b", "order <ORDER_ID>", text, flags=re.I)
    return text.strip("\n")


def fingerprint(text):
    template = re.sub(r"\b\d+\b", "#", normalized(clean(text)))
    return hashlib.sha256(template.encode()).hexdigest()


def audit_splits(examples, include_chat=False):
    """Reject cross-split conversations and repeated prompt templates before training."""
    owners = {}
    files = ["train", "validation", "test"]
    if include_chat:
        files.append("scratch_chat")
    for name in files:
        split = "train" if name == "scratch_chat" else name
        for number, line in enumerate((examples / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            keys = [(field, str(row[field])) for field in ("conversation_id", "customer_id") if row.get(field) is not None]
            prompt = row.get("message", row.get("text"))
            keys.append(("template", fingerprint(prompt)))
            for key in keys:
                previous = owners.setdefault(key, split)
                if previous != split:
                    raise ValueError(f"{split}:{number} shares {key[0]} with {previous}")


def build_data(examples, documents=64, include_chat=False):
    splits = load_splits(examples)
    audit_splits(examples, include_chat)
    exclude = {fingerprint(t) for split in ("validation", "test")
               for row in splits[split] for t in row.split_texts()}
    data = DatasetDict()
    for name, rows in splits.items():
        records = []
        for row in rows:
            messages = row.writing_request(auto_source=True).messages()
            records.append(dict(messages=messages, response=row.reference, task=row.task,
                                group=row.direction or row.task))
        if include_chat and name == "train":
            seen = {normalized(item["messages"][-1]["content"]) for item in records}
            for line in (examples / "scratch_chat.jsonl").read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                job = WritingRequest.from_mapping(record)
                response = message_text(record.get("response"), "response")
                if any(fingerprint(t) in exclude for t in [job.text, response, *[t for pair in job.history for t in pair]]):
                    raise ValueError("Chat example overlaps a held-out split")
                messages = job.messages()
                key = normalized(messages[-1]["content"])
                if key in seen:
                    raise ValueError("Duplicate chat prompt")
                seen.add(key)
                records.append(dict(messages=messages, response=response, task="chat", group="chat"))
        data[name] = Dataset.from_pandas(pd.DataFrame(records), preserve_index=False)
    texts = [note.text for note in reference_notes()]
    if CORPUS.is_file():
        articles = article_splits(squad_articles(CORPUS))[0]
        texts.extend(p["context"] for a in articles for p in a["paragraphs"])
    unique = {}
    for text in texts:
        key = fingerprint(text)
        if key not in exclude and text.strip():
            unique.setdefault(key, clean(text))
        if len(unique) >= documents:
            break
    return data, list(unique.values())


def tokenizer_for(texts, kind="bpe", vocab_size=768):
    if kind == "bpe":
        backend = Tokenizer(models.BPE(unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      special_tokens=SPECIAL, show_progress=False)
    elif kind == "wordpiece":
        backend = Tokenizer(models.WordPiece(unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.decoder = decoders.WordPiece()
        trainer = trainers.WordPieceTrainer(vocab_size=768, special_tokens=SPECIAL, show_progress=False)
    else:
        backend = Tokenizer(models.Unigram())
        backend.pre_tokenizer = pre_tokenizers.Metaspace()
        backend.decoder = decoders.Metaspace()
        trainer = trainers.UnigramTrainer(vocab_size=512, special_tokens=SPECIAL, unk_token="<unk>", show_progress=False)
    backend.train_from_iterator(texts, trainer)
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token=SPECIAL[0], bos_token=SPECIAL[1],
                                   eos_token=SPECIAL[2], unk_token=SPECIAL[3], mask_token=SPECIAL[4],
                                   additional_special_tokens=SPECIAL[5:], chat_template=TEMPLATE)


def tokenizer_comparison(texts):
    import io
    import sentencepiece as spm

    probe = "Pakistan ka capital Islamabad hai"
    report = {name: tokenizer_for(texts, name).tokenize(probe) for name in ("wordpiece", "unigram")}
    for name in ("unigram", "bpe"):
        buffer = io.BytesIO()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(texts), model_writer=buffer, vocab_size=512,
                                       model_type=name, hard_vocab_limit=False, minloglevel=2, num_threads=1)
        sp = spm.SentencePieceProcessor(model_proto=buffer.getvalue())
        report["sentencepiece_" + name] = sp.encode(probe, out_type=str)
    return report


def encode_chat(tokenizer, row, limit):
    prompt = tokenizer.apply_chat_template(row["messages"], add_generation_prompt=True, tokenize=True)
    target = tokenizer.encode(row["response"], add_special_tokens=False)
    if set(target) & set(tokenizer.all_special_ids):
        raise ValueError("Unexpected special token in reference")
    target.append(tokenizer.eos_token_id)
    if len(prompt) + len(target) > limit:
        raise ValueError("Training example exceeds context. Increase --context or split the sample.")
    return dict(input_ids=prompt + target, labels=[-100] * len(prompt) + target)


def chunks(tokenizer, texts, limit):
    rows = []
    start_ids = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)
        for start in range(0, len(ids), limit - 2):
            tokens = start_ids + ids[start:start+limit-2] + [tokenizer.eos_token_id]
            rows.append(dict(input_ids=tokens, labels=tokens.copy()))
    return rows
