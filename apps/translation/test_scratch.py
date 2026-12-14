import tempfile
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from ml.translation.knowledge import definition_answer, lesson_answer, roadmap_answer
from ml.translation.prompt import WritingRequest
from ml.translation.runtime import ModelError, ScratchRuntime, default_runtime
from ml.translation.scratch_model import (
    ASSISTANT, CONTEXT, END, FORMAT_VERSION, VOCABULARY, WIDTH, CharacterTransformer, byte_tokens,
)
from ml.translation.train_scratch import compare_held_out


ROADMAP_PROMPT = (
    "Deep learning k sab road map btao latest 2026 ka points ma sab topics btana "
    "sab major important topics databases sab kxh"
)
FOUNDATIONS_PROMPT = (
    "Python, NumPy aur Git seekho. Vectors, matrices, gradients, probability aur statistics cover karo. "
    "Neural networks se pehle linear aur logistic regression implement karo.\n\n"
    "yai sab points example k sath farmulas k sath sab kxh shear kro"
)


class ScratchTests(SimpleTestCase):
    def setUp(self):
        default_runtime.cache_clear()
        self.addCleanup(default_runtime.cache_clear)

    def test_scratch_is_default_without_ollama(self):
        with patch.dict("os.environ", clear=True):
            runtime = default_runtime()
        self.assertIsInstance(runtime, ScratchRuntime)

    def test_uses_saved_weights_through_the_message_endpoint(self):
        model = CharacterTransformer(VOCABULARY, CONTEXT, np.random.default_rng(0), width=WIDTH)
        for weights in model.weights.values():
            weights.fill(0)
        # The fixture gives the assistant marker a single output byte, then predicts EOS.
        model.weights["embedding"][ASSISTANT, 0] = 1
        model.weights["output"][0, byte_tokens("4")[0]] = 30
        model.weights["bias"][END] = 15
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.npz"
            np.savez(checkpoint, format_version=FORMAT_VERSION, **model.weights)
            with patch.dict("os.environ", {"TRANSLATION_BACKEND": "scratch", "ASTER_MODEL_CHECKPOINT": str(checkpoint)}):
                response = self.client.post(reverse("translation:translate"), {"message": "What is 2 + 2?"},
                                            content_type="application/json")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"answer": "4", "model": ScratchRuntime.label})

    def test_missing_weights_present_training_command(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = ScratchRuntime(Path(directory) / "absent.npz")
            with self.assertRaisesMessage(ModelError, "ml.translation.train_scratch"):
                runtime.prepare()

    def test_longer_checkpoint_uses_its_own_context_budget(self):
        model = CharacterTransformer(VOCABULARY, 1024, np.random.default_rng(0), width=WIDTH)
        for weights in model.weights.values():
            weights.fill(0)
        model.weights["embedding"][ASSISTANT, 0] = 1
        model.weights["output"][0, byte_tokens("4")[0]] = 30
        model.weights["bias"][END] = 15
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.npz"
            np.savez(checkpoint, format_version=FORMAT_VERSION, **model.weights)
            runtime = ScratchRuntime(checkpoint)
            self.assertEqual(runtime.translate(WritingRequest("Long prompt " * 30)), "4")
            with self.assertRaisesMessage(ModelError, "925 UTF-8 bytes"):
                runtime.translate(WritingRequest("Long prompt " * 85))

    def test_foundations_lookup_preserves_other_python_requests(self):
        for message in (
            "Give a Python example that reads nested JSON", "Translate the examples into French",
            "Explain logistic regression without examples in my uploaded report",
        ):
            with self.subTest(message=message):
                self.assertIsNone(lesson_answer(WritingRequest(message)))

    def test_more_nonmatching_replies_do_not_qualify_checkpoint_for_review(self):
        parent = {"writing": {"answered": 2, "exact_matches": 1}}
        noisier = {"writing": {"answered": 5, "exact_matches": 2}}
        improved = {"writing": {"answered": 3, "exact_matches": 2}}
        self.assertFalse(compare_held_out(parent, noisier)["eligible_for_review"])
        self.assertTrue(compare_held_out(parent, improved)["eligible_for_review"])

    def test_definition_lookup_leaves_other_requests_to_the_model(self):
        for message in (
            "translate deep learning into French", "deep learning ka latest roadmap batao",
            "compare deep learning with machine learning", "Does deep learning require a GPU?",
        ):
            with self.subTest(message=message):
                self.assertIsNone(definition_answer(WritingRequest(message)))

    def test_definition_endpoint_returns_sourced_answers_in_requested_language(self):
        runtime = ScratchRuntime()
        with patch("apps.translation.views.default_runtime", return_value=runtime), patch.object(
            runtime, "translate", side_effect=AssertionError("A reviewed definition can be answered directly"),
        ):
            for message, opening in (
                ("deep learnign kia ha", "Deep learning, machine learning ki"),
                ("What is deep learning?", "Deep learning is a branch"),
                ("deep learning kya hoti hai?", "Deep learning, machine learning ki"),
            ):
                with self.subTest(message=message):
                    response = self.client.post(reverse("translation:translate"), {"message": message},
                                                content_type="application/json")
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.json()["answer"].startswith(opening))
                    self.assertEqual(response.json()["sources"][0]["url"], "https://www.ibm.com/think/topics/deep-learning")

    def test_roadmap_endpoint_answers_reported_prompt_and_followup_in_context(self):
        runtime = ScratchRuntime()
        with patch("apps.translation.views.default_runtime", return_value=runtime), patch.object(
            runtime, "translate", side_effect=AssertionError("A reviewed roadmap can be answered directly"),
        ):
            for request, opening in (
                ({"message": ROADMAP_PROMPT}, "Python, NumPy aur Git"),
                ({"message": "What is a deep learning learning path?"}, "Learn Python, NumPy, Git"),
                ({"message": "aur iska roadmap btao", "history": [
                    {"user": "deep learning kia ha", "assistant": "A neural-network approach."},
                ]}, "Python, NumPy aur Git"),
            ):
                with self.subTest(request=request):
                    response = self.client.post(reverse("translation:translate"), request, content_type="application/json")
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(opening, response.json()["answer"])
                    self.assertIn("PostgreSQL", response.json()["answer"])
                    self.assertIn("MLflow", response.json()["answer"])
                    self.assertEqual(len(response.json()["sources"]), 5)

    def test_roadmap_keeps_unrelated_or_release_requests_on_regular_path(self):
        for message in (
            "SQL roadmap for beginners", "What is the latest PyTorch version for my deep learning roadmap?",
            "Translate deep learning roadmap to Urdu", "Write a poem about a deep learning roadmap",
        ):
            with self.subTest(message=message):
                self.assertIsNone(roadmap_answer(WritingRequest(message)))


class ScratchRetryTests(TestCase):
    def test_retry_resolves_previously_failed_definition_in_the_same_turn(self):
        runtime = ScratchRuntime()
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        reply = reverse("translation:reply", args=[chat["id"]])
        payload = {"message": "deep learnign kia ha", "request_id": str(uuid4())}
        with patch("apps.translation.workspace.default_runtime", return_value=runtime), patch.object(
            runtime, "translate", side_effect=ModelError("Aster Scratch had no answer.", 422),
        ) as generate:
            with patch("apps.translation.workspace.definition_answer", return_value=None):
                failed = self.client.post(reply, payload, content_type="application/json").json()["turn"]
            recovered = self.client.post(reply, {**payload, "retry": True}, content_type="application/json").json()["turn"]
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(recovered["id"], failed["id"])
        self.assertEqual(recovered["state"], "complete")
        self.assertIn("layers", recovered["answer"])
        self.assertEqual(recovered["sources"][0]["url"], "https://www.ibm.com/think/topics/deep-learning")
        generate.assert_called_once()

    def test_roadmap_retry_recovers_a_previously_failed_turn(self):
        runtime = ScratchRuntime()
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        reply = reverse("translation:reply", args=[chat["id"]])
        payload = {"message": ROADMAP_PROMPT, "request_id": str(uuid4())}
        with patch("apps.translation.workspace.default_runtime", return_value=runtime), patch.object(
            runtime, "translate", side_effect=ModelError("Aster Scratch had no answer.", 422),
        ) as generate:
            with patch("apps.translation.workspace.roadmap_answer", return_value=None):
                failed = self.client.post(reply, payload, content_type="application/json").json()["turn"]
            recovered = self.client.post(reply, {**payload, "retry": True}, content_type="application/json").json()["turn"]
        self.assertEqual(recovered["id"], failed["id"])
        self.assertEqual(recovered["state"], "complete")
        self.assertEqual(recovered["error"], "")
        self.assertIn("PostgreSQL", recovered["answer"])
        self.assertEqual(len(recovered["sources"]), 5)
        generate.assert_called_once()

    def test_foundations_retry_reuses_long_failed_turn(self):
        runtime = ScratchRuntime()
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        reply = reverse("translation:reply", args=[chat["id"]])
        payload = {"message": FOUNDATIONS_PROMPT, "request_id": str(uuid4())}
        self.assertGreater(len(FOUNDATIONS_PROMPT.encode()), 221)
        with patch("apps.translation.workspace.default_runtime", return_value=runtime), patch.object(
            runtime, "translate", side_effect=ModelError("Previous context limit", 422),
        ) as generate:
            with patch("apps.translation.workspace.lesson_answer", return_value=None):
                failed = self.client.post(reply, payload, content_type="application/json").json()["turn"]
            recovered = self.client.post(reply, {**payload, "retry": True}, content_type="application/json").json()["turn"]
        self.assertEqual(recovered["id"], failed["id"])
        self.assertEqual(recovered["state"], "complete")
        self.assertIn("`w_new = w − η∇L(w)`", recovered["answer"])
        self.assertIn("`p = 1/(1 + exp(−z))`", recovered["answer"])
        self.assertEqual(len(recovered["sources"]), 5)
        generate.assert_called_once()
