import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import patch
from uuid import uuid4

from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from ml.translation.live_sources import brave_passages, live_answer, mdn_passages, mwmbl_passages, news_items, public_question, wiki_articles
from ml.translation.prompt import WritingRequest
from ml.translation.runtime import ScratchNoAnswer, ScratchRuntime

from .test_scratch import FOUNDATIONS_PROMPT


class PublicSourceTests(SimpleTestCase):
    def setUp(self):
        for cache in (wiki_articles, news_items, mdn_passages, mwmbl_passages, brave_passages):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        env = patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "1", "ASTER_BRAVE_API_KEY": "", "ASTER_GENERAL_WEB": "0"})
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
        with patch("ml.translation.live_sources.local_passages", return_value=[]):
            self.assertIsNone(live_answer(WritingRequest("What is photosynthesis?")))
        fetch.assert_called_once()

    @patch("ml.translation.live_sources.fetch")
    def test_roman_urdu_why_question_extracts_topic_and_answers_uses(self, fetch):
        job = WritingRequest("deep learning ku zrori ha?")
        query = public_question(job)
        self.assertEqual(query.words, ("deep", "learning"))
        self.assertEqual(query.intent, "applications")
        answer = live_answer(job)
        self.assertIn("patterns", answer.text)
        self.assertIn("speech", answer.text)
        self.assertEqual(answer.references[0][1], "https://www.ibm.com/think/topics/deep-learning")
        fetch.assert_not_called()

    @patch("ml.translation.live_sources.fetch")
    def test_why_lookup_keeps_primary_topic_ahead_of_incidental_mentions(self, fetch):
        fetch.return_value = json.dumps({"query": {"pages": [
            {"pageid": 1, "title": "Ramsar Convention", "extract": "The treaty is used to protect wetlands."},
            {"pageid": 2, "title": "Wetland", "extract": "Wetlands provide habitats. They also help remove pollutants from water."},
        ]}}).encode()
        answer = live_answer(WritingRequest("Why are wetlands important?"))
        self.assertIn("provide habitats", answer.text)
        self.assertEqual(answer.references[0][1], "https://en.wikipedia.org/?curid=2")
        self.assertEqual(fetch.call_args.args[1]["exintro"], 1)

    @patch("ml.translation.live_sources.fetch")
    def test_technical_answers_retrieve_mdn_even_if_wikipedia_is_down(self, fetch):
        def response(endpoint, params):
            if endpoint.startswith("https://en.wikipedia.org"):
                raise TimeoutError()
            return json.dumps({"documents": [{
                "mdn_url": "/en-US/docs/Web/CSS/Guides/Box_alignment/In_grid_layout",
                "title": "Box alignment in grid layout",
                "summary": "CSS grid alignment controls how items are positioned inside their grid areas.",
            }]}).encode()

        fetch.side_effect = response
        answer = live_answer(WritingRequest("How does CSS grid alignment work?"))
        self.assertIn("positioned", answer.text)
        self.assertTrue(answer.references[0][1].startswith("https://developer.mozilla.org/"))
        self.assertEqual(fetch.call_count, 2)

    @patch("ml.translation.live_sources.fetch")
    def test_arbitrary_web_passages_are_ranked_and_linked_when_configured(self, fetch):
        def response(endpoint, params, headers=None):
            if endpoint.startswith("https://en.wikipedia.org"):
                return b'{"query":{"pages":[]}}'
            self.assertEqual(headers["X-Subscription-Token"], "test-key")
            return json.dumps({"grounding": {"generic": [
                {"title": "Football", "url": "https://example.test/football", "snippets": ["Football is a sport."]},
                {"title": "Plasma propulsion", "url": "https://example.test/plasma", "snippets": ["Plasma propulsion accelerates an ionized gas to produce thrust."]},
            ]}}).encode()

        fetch.side_effect = response
        with patch.dict("os.environ", {"ASTER_BRAVE_API_KEY": "test-key"}):
            answer = live_answer(WritingRequest("What is plasma propulsion?"))
        self.assertIn("produce thrust", answer.text)
        self.assertEqual(answer.references[0][1], "https://example.test/plasma")

    @patch("ml.translation.live_sources._mwmbl_next_request", 0.0)
    @patch("ml.translation.live_sources.fetch")
    def test_general_web_index_answers_a_bare_topic_without_credentials(self, fetch):
        def response(endpoint, params, headers=None):
            if endpoint.startswith("https://en.wikipedia.org"):
                return b'{"query":{"pages":[]}}'
            self.assertEqual(params["q"], "electric kiln controller")
            self.assertFalse(headers)
            return json.dumps({"results": [{
                "title": "Electric kiln controller guide",
                "url": "https://example.test/kiln-controller",
                "content": "An electric kiln controller regulates temperature across programmed firing stages.",
            }]}).encode()

        fetch.side_effect = response
        with patch.dict("os.environ", {"ASTER_GENERAL_WEB": "1", "ASTER_MWMBL_API_KEY": ""}):
            answer = live_answer(WritingRequest("Electric kiln controller"))
        self.assertIn("programmed firing stages", answer.text)
        self.assertEqual(answer.references[0][1], "https://example.test/kiln-controller")

    @patch("ml.translation.live_sources.fetch")
    def test_year_question_searches_outside_last_two_weeks_and_prefers_rather_than_predicts_results(self, fetch):
        year = datetime.now(timezone.utc).year - 1
        names = [
            (year - 1, "Past example wins the fictional science prize", "past"),
            (year, "Science prize winner prediction and odds", "preview"),
            (year, "How much prize money does the science prize winner get?", "aside"),
            (year, "Aster Foundation wins the science prize", "result"),
        ]
        items = []
        for item_year, title, slug in names:
            published = format_datetime(datetime(item_year, 6, 4, tzinfo=timezone.utc))
            items.append(f"<item><title>{title}</title><link>https://news.google.com/rss/articles/{slug}</link>"
                         f"<pubDate>{published}</pubDate><source>Example News</source></item>")
        fetch.return_value = ("<rss><channel>" + "".join(items) + "</channel></rss>").encode()
        answer = live_answer(WritingRequest(f"Who won the {year} science prize?"))
        self.assertIn(f"Dated coverage from {year}", answer.text)
        self.assertIn("Aster Foundation wins", answer.text)
        self.assertEqual(len(answer.references), 1)
        self.assertIn(f"after:{year}-01-01", fetch.call_args.args[1]["q"])

    @patch("ml.translation.live_sources._mwmbl_next_request", 0.0)
    @patch("ml.translation.live_sources.fetch")
    def test_undated_general_result_does_not_claim_to_answer_latest_question(self, fetch):
        def response(endpoint, params, headers=None):
            if endpoint.startswith("https://news.google.com"):
                return b"<rss><channel></channel></rss>"
            return json.dumps({"results": [{
                "title": "Electric kiln controller update",
                "url": "https://example.test/undated-controller",
                "content": "An electric kiln controller regulates temperature across programmed firing stages.",
            }]}).encode()

        fetch.side_effect = response
        with patch.dict("os.environ", {"ASTER_GENERAL_WEB": "1"}):
            answer = live_answer(WritingRequest("Latest electric kiln controller updates?"))
        self.assertIn("couldn't verify", answer.text)
        self.assertNotIn("programmed firing stages", answer.text)
        self.assertEqual(answer.references[0][1], "https://example.test/undated-controller")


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
