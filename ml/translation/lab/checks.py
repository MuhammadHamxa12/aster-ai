"""Run with python -m unittest ml.translation.lab.checks in the lab environment."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..train import batch_examples
from ..prompt import WritingRequest
from ..runtime import TransformersRuntime
from .basics import TinyLM, capitals, maths
from .corpus import ROOT, audit_splits, build_data, clean, encode_chat, fingerprint, tokenizer_for
from .experiments import pass_at_k, rouge_l
from .systems import systems_checks
from .feedback import metrics
from .models import causal


class LabChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_derivatives_and_tiny_model(self):
        result = maths()
        self.assertAlmostEqual(result["gradient"], -.3124, places=4)
        self.assertLess(result["after"], result["before"])
        report = capitals()
        self.assertEqual(report["predictions"], ["Islamabad"])
        self.assertLess(report["losses"][100], report["losses"][0])

    def test_causal_mask(self):
        model = TinyLM().eval()
        original = model(torch.tensor([[7, 1, 2, 3, 4]]))
        changed = model(torch.tensor([[7, 1, 2, 3, 5]]))
        torch.testing.assert_close(original[:, :-1], changed[:, :-1])

    def test_cleaning_and_template_hash(self):
        self.assertEqual(fingerprint("<p>Cancel order 42</p>"), fingerprint("cancel order 321"))
        self.assertIn("do not contact", clean("do not contact someone@example.test"))
        self.assertNotIn("@", clean("email someone@example.test"))

    def test_no_customer_or_template_leakage(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "train.jsonl").write_text('{"customer_id":7,"message":"cancel order 42"}')
            (folder / "test.jsonl").write_text('{"customer_id":9,"message":"refund status"}')
            validation = folder / "validation.jsonl"
            validation.write_text('{"customer_id":7,"message":"delivery date"}')
            with self.assertRaisesRegex(ValueError, "customer_id"):
                audit_splits(folder)
            validation.write_text('{"customer_id":8,"message":"cancel order 76"}')
            with self.assertRaisesRegex(ValueError, "template"):
                audit_splits(folder)

    def test_sharding_and_weighted_updates(self):
        report = systems_checks()
        self.assertLess(report["sparse_pairs"], report["full_pairs"])
        self.assertLess(report["max_gradient_error"], 1e-6)

    def test_shift_once_and_ignore_padding(self):
        data, texts = build_data(ROOT / "examples", 4)
        tok = tokenizer_for(texts)
        rows = [encode_chat(tok, data["train"][i], 1024) for i in (0, 1)]
        batch = batch_examples(rows, tok.pad_token_id)
        for row in rows:
            self.assertEqual(row["labels"][0], -100)
            self.assertEqual(row["labels"][-1], tok.eos_token_id)
        self.assertTrue((batch["labels"][batch["attention_mask"] == 0] == -100).all())
        model = causal("gpt2", len(tok), 1024, 32, 1).eval()
        output = model(**batch)
        expected = torch.nn.functional.cross_entropy(output.logits[:, :-1].flatten(0,1), batch["labels"][:, 1:].flatten())
        torch.testing.assert_close(output.loss, expected)

    def test_metrics(self):
        result = metrics(torch.tensor([1, 1, 0]), torch.tensor([1, 0, 0]))
        self.assertAlmostEqual(result["support"]["f1"], 2/3)
        self.assertAlmostEqual(pass_at_k(5, 2, 2), .7)
        self.assertAlmostEqual(rouge_l("صبح بخیر", "صبح بخیر"), 1.)

    def test_decoder_runtime_respects_context_and_drops_segment_ids(self):
        tok = tokenizer_for(["Hello world"])
        model = causal("qwen3", len(tok), 1024, 32, 1).eval()
        runtime = TransformersRuntime("tiny-qwen")
        runtime._loaded = torch, tok, model, torch.device("cpu")
        job = WritingRequest("Hello")

        def generate(input_ids, attention_mask, max_new_tokens, **kwargs):
            self.assertNotIn("token_type_ids", kwargs)
            self.assertEqual(input_ids.size(1) + max_new_tokens, 1024)
            answer = torch.tensor([tok.encode("Hello") + [tok.eos_token_id]])
            return torch.cat((input_ids, answer), dim=1)

        model.generate = generate
        self.assertEqual(runtime.translate(job), "Hello")

    def test_unauthorized_service_request(self):
        from fastapi.testclient import TestClient
        from .serve import app

        response = TestClient(app).post("/intent", json={"text": "hello"})
        self.assertEqual(response.status_code, 401)
