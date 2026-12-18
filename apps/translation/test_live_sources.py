import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import patch
from urllib.error import HTTPError
from uuid import uuid4

from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from ml.translation.live_sources import (
    SearchResults, brave_passages, corrected_topic, live_answer, mdn_passages, mwmbl_passages,
    news_items, public_question, read_wiki_page, wiki_articles,
)
from ml.translation.knowledge import Passage
from ml.translation.prompt import WritingRequest
from ml.translation.runtime import ScratchNoAnswer, ScratchRuntime

from .test_scratch import FOUNDATIONS_PROMPT


class PublicSourceTests(SimpleTestCase):
    def setUp(self):
        for cache in (wiki_articles, news_items, mdn_passages, mwmbl_passages, brave_passages, read_wiki_page):
            cache.cache_clear()
            self.addCleanup(cache.cache_clear)
        env = patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "1", "ASTER_BRAVE_API_KEY": "", "ASTER_GENERAL_WEB": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_unlisted_product_gets_clean_fresh_web_query(self):
        query = public_question(WritingRequest("Widget ka lastest versoin kia chal rha?"))
        self.assertTrue(query.fresh)
        self.assertEqual(query.words, ("widget", "version"))

    @patch("ml.translation.live_sources.fetch")
    def test_new_chat_recovers_topic_requeries_and_reads_corrected_list(self, fetch):
        def response(endpoint, params):
            if params.get("gsrsearch") == "vecotr database":
                return b'{"query":{"searchinfo":{"totalhits":0,"suggestion":"vector database"}}}'
            if params.get("gsrsearch") == "vector database":
                return b'{"query":{"pages":[{"pageid":9,"title":"Vector database","extract":"Vector databases store vectors."}]}}'
            self.assertEqual(params["pageid"], "9")
            return b'{"parse":{"text":"<h2>Implementations</h2><li>Aster</li><li>Birch</li><li>Cedar</li>"}}'

        fetch.side_effect = response
        answer = live_answer(WritingRequest("vecotr database knsi ha?"))
        self.assertIn("**vector database**", answer.text)
        self.assertIn("- Aster\n- Birch\n- Cedar", answer.text)
        self.assertEqual(answer.references[0][1], "https://en.wikipedia.org/?curid=9")
        self.assertEqual(fetch.call_count, 3)

    @patch("ml.translation.live_sources.retrieve")
    def test_prior_public_topic_can_confirm_a_swap_without_sending_chat_text(self, retrieve):
        retrieve.side_effect = [SearchResults(()), SearchResults((
            Passage("Solar cell", "A solar cell converts light to electricity.", "https://example.test/cell"),
        ))]
        job = WritingRequest("Sloar cell kaise kaam krta ha?", (("Solar cell kia ha?", "A private reply"),))
        answer = live_answer(job)
        self.assertIn("electricity", answer.text)
        self.assertEqual([c.args[0].words for c in retrieve.call_args_list], [("sloar", "cell"), ("solar", "cell")])
        self.assertNotIn("private", str(retrieve.call_args_list))

    def test_short_followups_inherit_only_public_topics(self):
        history = (("Explain cloud computing", "answer"), ("types batao", "another answer"))
        query = public_question(WritingRequest("deatil ma explain kro sab", history))
        self.assertEqual(query.words, ("cloud", "computing"))
        self.assertEqual(query.intent, "list")
        self.assertTrue(query.detail)
        self.assertTrue(public_question(WritingRequest("latest news", history)).fresh)
        self.assertIsNone(public_question(WritingRequest("examples do", (("What is my password?", "secret"),))))
        self.assertIsNone(public_question(WritingRequest("examples do")))

    def test_correction_rejects_changed_constraints_and_injected_terms(self):
        self.assertEqual(corrected_topic(("qunatum", "compuing"), "quantum computing"), ("quantum", "computing"))
        for original, proposed in [
            ("carbon 2026", "carbon 2025"), ("django 5.1", "django 5.2"), ("ml", "nl"),
            ("travel", "travel deals"), ("france", "prague"), ("cloud", "cloud!"),
            ("muscle", "muscle"), ("europe", {"bad": "payload"}),
        ]:
            self.assertIsNone(corrected_topic(tuple(original.split()), proposed))

    @patch("ml.translation.live_sources.retrieve")
    def test_exact_article_beats_alternative_spelling(self, retrieve):
        retrieve.return_value = SearchResults((
            Passage("Planet", "A planet orbits a star.", "https://example.test/planet", "Wikipedia"),
        ), suggestion="planets")
        answer = live_answer(WritingRequest("What is a planet?"))
        self.assertIn("orbits", answer.text)
        retrieve.assert_called_once()

    @patch("ml.translation.live_sources.retrieve")
    def test_adaptive_search_prefers_supported_correction_over_typo_in_comment(self, retrieve):
        retrieve.side_effect = [
            SearchResults((Passage("Comment", "I love photosyntheiss.", "https://example.test/comment"),),
                          suggestion="photosynthesis", no_hits=True),
            SearchResults((Passage("Photosynthesis", "Photosynthesis converts energy.", "https://example.test/science"),)),
        ]
        answer = live_answer(WritingRequest("What is photosyntheiss?"))
        self.assertIn("converts energy", answer.text)
        self.assertEqual(answer.references[0][1], "https://example.test/science")

    @patch("ml.translation.live_sources.local_passages", return_value=[])
    @patch("ml.translation.live_sources.retrieve")
    def test_retry_is_bounded_and_never_treats_a_suggestion_as_an_answer(self, retrieve, local):
        retrieve.side_effect = [SearchResults((), suggestion="machine"), SearchResults((), suggestion="machien")]
        self.assertIsNone(live_answer(WritingRequest("What is a machien?")))
        self.assertEqual(retrieve.call_count, 2)

    @patch("ml.translation.live_sources.fetch")
    def test_dated_retry_preserves_year_and_does_not_answer_from_encyclopedia(self, fetch):
        year = datetime.now(timezone.utc).year - 1

        def response(endpoint, params):
            if "gsrsearch" in params:
                return b'{"query":{"searchinfo":{"suggestion":"space telescope"},"pages":[{"pageid":4,"title":"Space telescope","extract":"A space telescope is an instrument."}]}}'
            return b"<rss><channel></channel></rss>"

        fetch.side_effect = response
        self.assertIsNone(live_answer(WritingRequest(f"Space telesocpe news {year}?")))
        searches = [c.args[1]["q"] for c in fetch.call_args_list if "q" in c.args[1]]
        self.assertEqual(len(searches), 2)
        self.assertIn(f"space telescope after:{year}-01-01", searches[1])

    @patch("ml.translation.live_sources.fetch")
    def test_recent_search_retries_transient_gateway_failure_without_widening_dates(self, fetch):
        year = datetime.now(timezone.utc).year
        fetch.side_effect = [
            HTTPError("https://news.google.com", 502, "Bad gateway", {}, None),
            b"<rss><channel></channel></rss>", b'{"query":{}}',
        ]
        self.assertIsNone(live_answer(WritingRequest(f"Latest ocean currents news {year}?")))
        searches = [c.args[1]["q"] for c in fetch.call_args_list if "q" in c.args[1]]
        self.assertEqual(searches, ["ocean currents when:14d"] * 2)

    @patch("ml.translation.live_sources.fetch")
    def test_large_article_uses_compact_outline_for_list(self, fetch):
        sections = [{"level": "2", "line": "History"}, {"level": "3", "line": "1990s"},
                    {"level": "2", "line": "Approaches"}, {"level": "3", "line": "First"},
                    {"level": "3", "line": "<span>Second</span>"}, {"level": "3", "line": "Third"}]
        fetch.side_effect = [
            b'{"query":{"pages":[{"pageid":7,"title":"Topic","extract":"Topic is a field."}]}}',
            b"x" * 256_001, json.dumps({"parse": {"sections": sections}}).encode(),
        ]
        answer = live_answer(WritingRequest("Topic ki types btao"))
        self.assertIn("Approaches", answer.text)
        self.assertIn("Second", answer.text)
        self.assertNotIn("1990s", answer.text)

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
