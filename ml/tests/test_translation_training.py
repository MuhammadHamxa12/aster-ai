import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ml.translation.data import Example, load_splits
from ml.translation.prompt import TranslationRequest
from ml.translation.train import encode_example


class TranslationTrainingTests(unittest.TestCase):
    def test_reference_tokens_and_end_marker_are_supervised(self):
        tokenizer = Mock(eos_token_id=4, all_special_ids=[4, 5])
        tokenizer.apply_chat_template.return_value = [1, 2]
        tokenizer.encode.return_value = [3]
        example = Example(TranslationRequest("سلام", "English", "Urdu"), "Hello", "sample.jsonl:1")
        encoded = encode_example(tokenizer, example, max_length=4)
        self.assertEqual(encoded["input_ids"], [1, 2, 3, 4])
        self.assertEqual(encoded["labels"], [-100, -100, 3, 4])
        with self.assertRaisesRegex(ValueError, "sample.jsonl:1"):
            encode_example(tokenizer, example, max_length=3)

    def test_reversed_example_cannot_leak_into_a_second_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = {
                "train": ("Hello", "سلام", "English", "Urdu"),
                "validation": ("سلام", "Hello", "Urdu", "English"),
                "test": ("Thank you", "شکریہ", "English", "Urdu"),
            }
            for split, (source, reference, source_language, target_language) in rows.items():
                (root / f"{split}.jsonl").write_text(json.dumps({
                    "text": source,
                    "translation": reference,
                    "source_language": source_language,
                    "target_language": target_language,
                }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "text also occurs in the train split"):
                load_splits(root)
