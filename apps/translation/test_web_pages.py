from unittest.mock import patch

from django.test import SimpleTestCase

from ml.translation.live_sources import answer_from_pages, public_question
from ml.translation.knowledge import Passage
from ml.translation.prompt import WritingRequest
from ml.translation.web_pages import parse_page, public_host, resolve_public_ips


class SourcePageTests(SimpleTestCase):
    def test_extracts_generic_lists_and_ignores_navigation_and_citations(self):
        page = parse_page("""
            <nav><li>Menu item</li></nav><h2>Implementations</h2>
            <p>Examples of distributed message brokers.</p>
            <table><tr><th>Name</th><th>License</th></tr>
            <tr><td>Alpha<sup>[2]</sup></td><td>MIT</td></tr>
            <tr><td>Beta</td><td>Apache</td></tr><tr><td>Gamma</td><td>BSD</td></tr></table>
        """)
        query = public_question(WritingRequest("Distributed message brokers knsi knsi hain?"))
        with patch("ml.translation.live_sources.load_page", return_value=page):
            result = answer_from_pages(query, [Passage("Distributed message brokers", "Examples of brokers.",
                                                       "https://example.test/brokers", "Example")])
        self.assertIn("- Alpha\n- Beta\n- Gamma", result.text)
        self.assertNotIn("Menu item", result.text)
        self.assertNotIn("[2]", result.text)

    def test_named_detail_and_acronym_are_processed_as_a_new_topic(self):
        job = WritingRequest("RAG ko deatil ma explain kro", (("Vector database kya hai?", "Database answer."),))
        query = public_question(job)
        self.assertTrue(query.detail)
        self.assertEqual(query.words, ("retrieval", "augmented", "generation"))

    @patch("ml.translation.web_pages.socket.getaddrinfo")
    def test_private_addresses_are_blocked_before_connecting(self, lookup):
        with self.assertRaises(ValueError):
            public_host("https://example.test:8443/admin")
        with self.assertRaises(ValueError):
            public_host("https://local:password@example.test/")
        lookup.return_value = [(None, None, None, None, ("8.8.8.8", 443)),
                               (None, None, None, None, ("127.0.0.1", 443))]
        with self.assertRaises(ValueError):
            resolve_public_ips("example.test")

    def test_fresh_lookup_does_not_use_an_undated_page_for_a_direct_answer(self):
        query = public_question(WritingRequest("Latest distributed message broker updates?"))
        page = parse_page("<p>The broker integrates with external systems, supports secure delivery and keeps an event history.</p>")
        with patch("ml.translation.live_sources.load_page", return_value=page):
            result = answer_from_pages(query, [Passage("Distributed message broker", "Broker update.",
                                                       "https://example.test/broker", "Example")])
        self.assertIsNone(result)
