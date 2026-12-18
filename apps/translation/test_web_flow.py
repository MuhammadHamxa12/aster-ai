"""Exercise the same public retrieval path used by new and saved chats."""
import json
from unittest.mock import patch
from uuid import uuid4

from django.test import TestCase
from django.urls import reverse

from ml.translation import docs_search
from ml.translation.freshness import CurrentAnswer
from ml.translation.live_sources import (
    SearchResults, deeper_search, live_answer, public_question, wiki_articles,
)
from ml.translation.prompt import WritingRequest
from ml.translation.runtime import ScratchRuntime

from .workspace import verified_answer


class WebFlowTests(TestCase):
    def setUp(self):
        env = patch.dict("os.environ", {"ASTER_GENERAL_WEB": "1", "ASTER_LIVE_SOURCES": "1",
                                       "ASTER_BRAVE_API_KEY": ""})
        env.start()
        self.addCleanup(env.stop)
        wiki_articles.cache_clear()
        self.addCleanup(wiki_articles.cache_clear)

    @patch("ml.translation.live_sources.mwmbl_passages", side_effect=TimeoutError())
    @patch("ml.translation.live_sources.wiki_passages", return_value=SearchResults((), no_hits=True))
    def test_new_streamed_chat_uses_live_document_before_local_snapshot(self, wiki, web):
        question = "laravel ma dependencay injection kia ha?"
        url = "https://laravel.com/php/docs/example.md"
        index = "1. [Example](/php/docs/example.md)\n2. [Unsafe](https://other.test/page.md)"
        page = "# Example\n\nDependency injection allows a service to receive an object from the calling code."
        pages = {"https://laravel.com/llms/search?q=dependencay+injection": index, url: page}
        chat = self.client.post(reverse("translation:chats"), {}, content_type="application/json").json()["chat"]
        with (
            patch.object(docs_search, "document", side_effect=lambda u, bucket: pages[u]) as read,
            patch("apps.translation.workspace.default_runtime", return_value=ScratchRuntime()),
            patch("apps.translation.workspace.local_answer", side_effect=AssertionError("Local lookup")),
        ):
            response = self.client.post(
                reverse("translation:reply", args=[chat["id"]]),
                {"message": question, "request_id": str(uuid4())},
                content_type="application/json", HTTP_ACCEPT="application/x-ndjson",
            )
            events = [json.loads(chunk) for chunk in response.streaming_content]
        self.assertEqual([e["event"] for e in events], ["started", "checking_sources", "finished"])
        turn = events[-1]["turn"]
        self.assertEqual(turn["message"], question)
        self.assertIn("from the calling code", turn["answer"])
        self.assertEqual(turn["sources"][0]["url"], url)
        self.assertEqual(read.call_count, 2)

    @patch("ml.translation.live_sources.mwmbl_passages", return_value=[])
    @patch("ml.translation.live_sources.wiki_passages", return_value=SearchResults(()))
    def test_dynamic_html_index_rejects_external_links_and_follows_a_new_topic(self, wiki, web):
        url = "https://docs.djangoproject.com/en/stable/topics/components/"
        pages = {
            docs_search.INDEXES["django"]: '<a href="/">Home</a><a href="//other.test/">Widgets</a>'
                                           '<a href="../topics/components/">Widgets</a>',
            url: "<html><p>Widgets are components for presenting data from a form to the user.</p></html>",
        }
        with patch.object(docs_search, "document", side_effect=lambda u, bucket: pages[u]):
            answer = live_answer(WritingRequest("What are widgets in Django?"))
        self.assertIn("presenting data", answer.text)
        self.assertEqual(answer.references[0][1], url)

    @patch("ml.translation.live_sources.mwmbl_passages", return_value=[])
    @patch("ml.translation.live_sources.fetch")
    def test_scoped_correction_preserves_qualifier_and_recovers_on_unlisted_subject(self, fetch, web):
        def response(endpoint, params):
            if params["gsrsearch"] == "sloar cells":
                return b'{"query":{"searchinfo":{"totalhits":0,"suggestion":"solar cells"}}}'
            if params["gsrsearch"] == "solar cells":
                return b'{"query":{"pages":[{"title":"Solar cells","pageid":5,"extract":"Solar cells generate electricity from sunlight."}]}}'
            return b'{"query":{"pages":[]}}'

        fetch.side_effect = response
        answer = live_answer(WritingRequest("What are sloar cells in spacecraft?"))
        self.assertIn("solar cells spacecraft", answer.text)
        self.assertIn("General concept only", answer.text)
        self.assertIn("sunlight", answer.text)
        self.assertIn(("solar", "cells", "spacecraft"), [call.args[0] for call in web.call_args_list])

    @patch("ml.translation.live_sources.fetch")
    def test_full_text_recovery_requires_evidence_in_the_body(self, fetch):
        fetch.return_value = json.dumps({"query": {"pages": [{
            "title": "Climate", "pageid": 30,
            "extract": "An introduction about the sea.\n== Origins ==\nOcean salinity measures dissolved salts in seawater.",
        }]}}).encode()
        query = public_question(WritingRequest("Explain ocean salinity"))
        self.assertIn("dissolved salts", deeper_search(query).text)
        self.assertNotIn("exintro", fetch.call_args.args[1])
        self.assertIsNone(deeper_search(public_question(WritingRequest("Ocean salinity temperature"))))

    @patch("ml.translation.live_sources.retrieve")
    def test_fresh_queries_cannot_reuse_undated_explanations(self, retrieve):
        retrieve.return_value = SearchResults(())
        with patch("ml.translation.live_sources.wiki_passages", return_value=SearchResults(())):
            job = WritingRequest("Django middleware news today?")
            query = public_question(job)
            self.assertIsNone(docs_search.scope(query))
            self.assertIsNone(deeper_search(query))
            self.assertIsNone(live_answer(job))

    def test_private_and_offline_tasks_never_start_discovery(self):
        with patch("ml.translation.live_sources.retrieve") as provider:
            self.assertIsNone(live_answer(WritingRequest("Translate to Urdu: Laravel middleware")))
            self.assertIsNone(live_answer(WritingRequest("What is my password in Django?")))
            with patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "0"}):
                self.assertIsNone(live_answer(WritingRequest("Laravel middleware kia hai?")))
            provider.assert_not_called()

    def test_web_first_then_stable_vector_fallback(self):
        job = WritingRequest("How do car engines work?")
        with patch("apps.translation.workspace.live_answer", return_value=None), patch(
            "apps.translation.workspace.local_answer", return_value=CurrentAnswer("Offline answer")
        ):
            self.assertEqual(verified_answer(job, ScratchRuntime()).text, "Offline answer")
