import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import patch
from uuid import uuid4

from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from ml.translation.live_sources import live_answer, news_items, wiki_articles
from ml.translation.prompt import WritingRequest
from ml.translation.runtime import ScratchNoAnswer, ScratchRuntime

from .test_scratch import FOUNDATIONS_PROMPT


class PublicSourceTests(SimpleTestCase):
    def setUp(self):
        for cache in (wiki_articles, news_items):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        env = patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "1"})
        env.start()
        self.addCleanup(env.stop)

    @patch("ml.translation.live_sources.fetch")
    def test_wikipedia_search_links_relevant_article_for_a_new_topic(self, fetch):
        fetch.return_value = json.dumps({"query": {"pages": [
            {"index": 1, "pageid": 1, "title": "Botany", "extract": "Botany is the study of plants."},
            {"index": 2, "pageid": 24544, "title": "Photosynthesis", "extract": "Photosynthesis converts light energy into chemical energy. Plants use this process."},
        ]}}).encode()
        answer = live_answer(WritingRequest("Photosynthesis kya hai?"))
        self.assertIn("chemical energy", answer.text)
        self.assertEqual(answer.references[0][1], "https://en.wikipedia.org/?curid=24544")
        self.assertEqual(fetch.call_args.args[1]["gsrsearch"], "photosynthesis")

    @patch("ml.translation.live_sources.fetch")
    def test_current_news_uses_dated_results_and_filters_stale_links(self, fetch):
        now = datetime.now(timezone.utc)
        items = []
        for days, link in ((1, "https://news.google.com/rss/articles/live"),
                           (20, "https://news.google.com/rss/articles/stale"),
                           (1, "https://example.test/untrusted")):
            published = format_datetime(now - timedelta(days=days))
            items.append(f"<item><title>Pakistan economy update - Example News</title><link>{link}</link>"
                         f"<pubDate>{published}</pubDate><source>Example News</source></item>")
        fetch.return_value = ("<rss><channel>" + "".join(items) + "</channel></rss>").encode()
        answer = live_answer(WritingRequest("Latest Pakistan economy news?"))
        self.assertEqual(len(answer.references), 1)
        self.assertIn("/live", answer.references[0][1])
        self.assertIn("Recent headlines", answer.text)

    @patch("ml.translation.live_sources.fetch", side_effect=TimeoutError())
    def test_private_and_disabled_lookup_stay_local_and_outage_is_handled(self, fetch):
        self.assertIsNone(live_answer(WritingRequest("What is my address?")))
        self.assertIsNone(live_answer(WritingRequest("What is my password? test@example.test")))
        self.assertIsNone(live_answer(WritingRequest("Write an explanation for my client")))
        with patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "0"}):
            self.assertIsNone(live_answer(WritingRequest("What is photosynthesis?")))
        fetch.assert_not_called()
        self.assertIsNone(live_answer(WritingRequest("What is photosynthesis?")))
        fetch.assert_called_once()


class LiveWorkspaceTests(TestCase):
    def test_contextual_detail_expands_the_previous_lesson(self):
        runtime = ScratchRuntime()
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        reply = reverse("translation:reply", args=[chat["id"]])
        with patch("apps.translation.workspace.default_runtime", return_value=runtime), patch(
            "apps.translation.workspace.live_answer", side_effect=AssertionError("Local lesson should not search"),
        ):
            for message in (FOUNDATIONS_PROMPT, "deatil ma explain kro sab", "deatil ma explain kro sab"):
                turn = self.client.post(reply, {"message": message, "request_id": str(uuid4())},
                                        content_type="application/json").json()["turn"]
                self.assertEqual(turn["state"], "complete")
                self.assertFalse(turn["error"])
            self.assertIn("3.6864", turn["answer"])
            self.assertIn("0.693", turn["answer"])

    def test_new_chat_with_no_source_returns_clarification_instead_of_failed_turn(self):
        runtime = ScratchRuntime()
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        with patch("apps.translation.workspace.default_runtime", return_value=runtime), patch(
            "apps.translation.workspace.live_answer", return_value=None,
        ), patch.object(runtime, "translate", side_effect=ScratchNoAnswer("No model answer", 422)):
            reply = reverse("translation:reply", args=[chat["id"]])
            turn = self.client.post(reply, {"message": "deatil ma explain kro sab", "request_id": str(uuid4())},
                                    content_type="application/json").json()["turn"]
        self.assertEqual(turn["state"], "complete")
        self.assertIn("Kis topic", turn["answer"])
        self.assertEqual(turn["sources"], [])
