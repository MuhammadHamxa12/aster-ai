import json
from unittest.mock import patch
from uuid import uuid4

from django.test import TestCase
from django.urls import reverse

from ml.translation.conversation import prepare_ollama, public_chat_query, refine_query
from ml.translation.freshness import CurrentAnswer
from ml.translation.knowledge import Passage
from ml.translation.live_sources import SearchResults, public_question
from ml.translation.ollama_service import PORTABLE_OLLAMA_URL
from ml.translation.prompt import WritingRequest
from ml.translation.runtime import OllamaRuntime


class ConversationTests(TestCase):
    def setUp(self):
        self.runtime = OllamaRuntime("local-test", PORTABLE_OLLAMA_URL, 5)
        self.enterContext(patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "1"}))
        for component in ("views", "workspace"):
            self.enterContext(patch(f"apps.translation.{component}.default_runtime", return_value=self.runtime))
        self.search = self.enterContext(patch("ml.translation.conversation.live_answer", return_value=None))
        self.local = self.enterContext(patch("ml.translation.conversation.local_answer", return_value=None))
        self.enterContext(patch("ml.translation.conversation.ground_question", side_effect=lambda job: job))
        self.plan = self.enterContext(patch.object(self.runtime, "search_terms", return_value=""))

    def test_no_hits_still_generates_and_preserves_the_conversation(self):
        message = "Why are bubbles round?"
        with patch.object(self.runtime, "translate", return_value="Surface tension minimizes the area.") as model:
            data = self.client.post(reverse("translation:translate"), {
                "message": message, "history": [{"user": "Hi", "assistant": "Hello"}],
            }, content_type="application/json").json()
        self.assertIn("Surface tension", data["answer"])
        self.assertNotIn("sources", data)
        self.assertEqual(model.call_args.args[0], WritingRequest(message, (("Hi", "Hello"),)))
        self.search.assert_called_once()
        self.local.assert_called_once()
        self.assertNotIn("Hello", str(self.plan.call_args))

    def test_stream_sends_live_evidence_to_model_then_stores_actual_links(self):
        source = ("Publisher", "https://example.org/topic", "")
        self.search.return_value = CurrentAnswer("Publisher evidence from the web.", (source,))
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        with patch.object(self.runtime, "stream_reply", return_value=(s for s in ("Generated ", "answer"))) as model:
            response = self.client.post(reverse("translation:reply", args=[chat["id"]]), {
                "message": "Explain negative feedback loops", "request_id": str(uuid4()),
            }, content_type="application/json", HTTP_ACCEPT="application/x-ndjson")
            events = [json.loads(chunk) for chunk in response.streaming_content]
        self.assertEqual([e["event"] for e in events], ["started", "checking_sources", "delta", "delta", "finished"])
        self.assertIn("Publisher evidence", model.call_args.args[0].messages()[0]["content"])
        turn = events[-1]["turn"]
        self.assertEqual(turn["answer"], "Generated answer")
        self.assertEqual(turn["sources"], [{"title": source[0], "url": source[1]}])
        self.plan.assert_not_called()

    def test_planner_gets_one_search_retry_and_cannot_supply_evidence(self):
        self.plan.return_value = "bicycle gear ratio"
        job = WritingRequest("Bicycle gears kesay chalty hain?")
        source = Passage("Bicycle gear ratio", "Bicycle gear ratio determines the distance per turn.",
                         "https://example.org/gears")
        with patch("ml.translation.conversation.retrieve", return_value=SearchResults((source,))) as retrieve:
            direct, prepared = prepare_ollama(job, self.runtime)
        self.assertIsNone(direct)
        self.assertEqual(retrieve.call_count, 1)
        self.assertEqual(retrieve.call_args.args[0].words, ("bicycle", "gear", "ratio"))
        self.assertIn("distance per turn", prepared.references[0][2])
        self.assertEqual(prepared.text, job.text)

    def test_rewrite_preserves_constraints_and_is_local_only(self):
        query = public_question(WritingRequest("What is the latest satellite news in 2026?"))
        for proposed in ("satellite 2024", "unrelated event 2026", "satellite http://example.org 2026"):
            self.plan.return_value = proposed
            self.assertIsNone(refine_query(query, self.runtime))
        self.plan.return_value = "satellite launches 2026"
        revised = refine_query(query, self.runtime)
        self.assertTrue(revised.fresh)
        self.assertEqual(revised.year, 2026)
        self.runtime.is_local = False
        self.assertIsNone(refine_query(query, self.runtime))

    def test_multiple_suggestions_use_only_first_validated_phrase(self):
        query = public_chat_query(WritingRequest("Norway mein bijli ki qeemat kya hai?"))
        self.plan.return_value = "Norway electricity price, second option, third option"
        refined = refine_query(query, self.runtime)
        self.assertEqual(refined.words, ("norway", "electricity", "price"))
        self.assertTrue(refined.fresh)
        self.plan.return_value = "irrelevant response, Norway electricity price"
        self.assertIsNone(refine_query(query, self.runtime))

    def test_format_request_is_preserved_for_generation_only(self):
        job = WritingRequest("What is gravitational lensing? Answer in one sentence.")
        _, prepared = prepare_ollama(job, self.runtime)
        self.assertEqual(prepared.text, job.text)
        self.assertEqual(self.search.call_args.kwargs["search"].words, ("gravitational", "lensing"))

    def test_failed_current_lookup_does_not_generate_an_unverified_fact(self):
        with patch.object(self.runtime, "translate") as model:
            data = self.client.post(reverse("translation:translate"), {
                "message": "What is the current price of copper?",
            }, content_type="application/json").json()
        self.assertIn("verify", data["answer"])
        model.assert_not_called()
        self.local.assert_not_called()

    def test_translation_editing_and_secrets_stay_out_of_search(self):
        for text in ("Translate to Urdu: rocket fuel", "Make it more polite.", "Is my password secure?",
                     "Average of 17, 11 and 14?", "How much is 9 * 5?"):
            job = WritingRequest(text)
            self.assertEqual(prepare_ollama(job, self.runtime), (None, job))
        self.search.assert_not_called()
        self.plan.assert_not_called()
