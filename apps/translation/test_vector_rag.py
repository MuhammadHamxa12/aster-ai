from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from django.test import TestCase
from django.urls import reverse

from ml.translation.freshness import CurrentAnswer
from ml.translation.knowledge import Passage
from ml.translation.live_sources import compose, public_question
from ml.translation.prompt import WritingRequest
from ml.translation.rag import local_answer
from ml.translation.runtime import ModelError, ScratchRuntime, TransformersRuntime
from ml.translation.vector_db import build, chunks, search

from .workspace import verified_answer


class VectorTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "db.sqlite3"
        self.encoder = self.path.with_suffix(".npy")
        self.note = Passage("Solar panel", "A solar panel converts sunlight into electricity. Cells form an array.",
                            "https://example.org/energy", "photovoltaic", roman_urdu="Solar panel dhoop se bijli banata hai.")
        self.extra = Passage("Ocean", "Ocean tides are driven by gravity.", "https://example.org/ocean")
        self.assertEqual(build(self.path, [self.extra, self.note, self.extra], self.encoder), 2)
        env = patch.dict("os.environ", {"ASTER_VECTOR_DB": str(self.path), "ASTER_VECTOR_SEARCH": "1",
                                        "ASTER_RAG_GENERATE": "0", "ASTER_LIVE_SOURCES": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_persistent_search_and_atomic_rebuild(self):
        self.assertEqual(search(self.path, "solar panels")[0].url, self.note.url)
        with self.assertRaises(ValueError):
            build(self.path, [Passage("Bad", "invalid URL", "javascript:bad")], self.encoder)
        self.assertEqual(search(self.path, "ocean")[0], self.extra)
        build(self.path, [self.note], self.encoder)
        self.assertEqual(len(search(self.path, "solar panel")), 1)
        self.assertIsNone(local_answer(WritingRequest("Explain ocean tides"), ScratchRuntime()))

    def test_two_endpoints_and_followup(self):
        url = reverse("translation:translate")
        message = "Solar panel kia hai?"
        with patch("apps.translation.views.default_runtime", return_value=ScratchRuntime()):
            result = self.client.post(url, {"message": message}, content_type="application/json").json()
        self.assertEqual(result["answer"], self.note.roman_urdu)
        self.assertEqual(result["sources"][0]["url"], self.note.url)
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        with patch("apps.translation.workspace.default_runtime", return_value=ScratchRuntime()):
            for prompt in ("What is a solar panel?", "tell me more"):
                turn = self.client.post(reverse("translation:reply", args=[chat["id"]]),
                                        {"message": prompt, "request_id": str(uuid4())},
                                        content_type="application/json").json()["turn"]
                self.assertIn("sunlight", turn["answer"])
                self.assertEqual(turn["sources"][0]["url"], self.note.url)

    def test_block_weak_matches_and_keep_time_sensitive_queries_live(self):
        runtime = ScratchRuntime()
        for question in ("What is solar panel legislation?", "Translate to Urdu: What is a solar panel?",
                         "solar panel price", "my password solar panel", "2026 solar panels"):
            self.assertIsNone(local_answer(WritingRequest(question), runtime), question)
        dated = CurrentAnswer("live only")
        self.assertIn("disabled", verified_answer(WritingRequest("solar panel price"), runtime).text)
        with patch("apps.translation.workspace.live_answer", return_value=dated), patch(
            "ml.translation.rag.search", side_effect=AssertionError("Unexpected static lookup")
        ):
            self.assertEqual(verified_answer(WritingRequest("latest solar panel news"), runtime), dated)

    def test_generates_with_evidence_and_falls_back_to_source(self):
        job = WritingRequest("What is a solar panel?")
        model = TransformersRuntime("local")
        with patch.dict("os.environ", {"ASTER_RAG_GENERATE": "1"}), patch.object(
            model, "translate", side_effect=["Grounded", ModelError("Context too short")]
        ) as generate:
            result = local_answer(job, model)
            self.assertEqual(result.text, "Grounded")
            self.assertEqual(generate.call_args.args[0].references, result.references)
            self.assertIn("sunlight", generate.call_args.args[0].messages()[0]["content"])
            with self.assertLogs("ml.translation.rag"):
                self.assertIn("sunlight", local_answer(job, model).text)

    def test_unrelated_mentions_do_not_override_the_next_provider(self):
        doc = Passage("State boundaries", "The state is bordered by a lake, rivers and nearby capital cities.",
                      "https://example.org/geography")
        build(self.path, [doc], self.encoder)
        job = WritingRequest("What is the capital of the state?")
        with patch("apps.translation.workspace.live_answer", return_value=CurrentAnswer("web result")):
            self.assertEqual(verified_answer(job, ScratchRuntime()).text, "web result")

    def test_relation_is_preserved_in_web_ranking(self):
        query = public_question(WritingRequest("What is the capital of Pakistan?"))
        wrong = Passage("Capital punishment in Pakistan", "Capital punishment is legal in Pakistan.",
                        "https://example.org/wrong")
        correct = Passage("Islamabad", "Islamabad is the capital of Pakistan.", "https://example.org/right")
        historical = Passage("History", "Karachi was the capital of Pakistan.", "https://example.org/old")
        self.assertIsNone(compose(query, [wrong, historical]))
        past = public_question(WritingRequest("What was the capital of Pakistan?"))
        self.assertEqual(compose(past, [correct, historical]).references[0][1], historical.url)
        self.assertEqual(compose(query, [wrong, correct]).references[0][1], correct.url)

    def test_long_chunks_and_missing_or_corrupt_snapshot(self):
        self.assertTrue(all(len(chunk) <= 1100 for chunk in chunks(Passage("Long", "abc. "*1500, self.note.url))))
        self.path.write_bytes(b"corrupt")
        with self.assertLogs("ml.translation.rag"):
            self.assertIsNone(local_answer(WritingRequest("What is a solar panel?"), ScratchRuntime()))
        with patch.dict("os.environ", {"ASTER_VECTOR_DB": str(self.encoder)}):
            self.assertIsNone(local_answer(WritingRequest("What is a solar panel?"), ScratchRuntime()))
