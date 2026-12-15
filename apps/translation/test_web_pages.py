from unittest.mock import patch

from django.test import SimpleTestCase

from ml.translation.live_sources import answer_from_pages, candidate_pages, list_from_page, public_question, related_sources
from ml.translation.knowledge import Passage
from ml.translation.prompt import WritingRequest
from ml.translation.web_pages import parse_page, public_host, resolve_public_ips


class SourcePageTests(SimpleTestCase):
    def test_topic_list_outranks_incidental_tables_and_skips_symbols(self):
        query = public_question(WritingRequest("Probability distributions knsi hain?"))
        pages = [Passage(title, "Information on probability distributions.", f"https://example.test/{i}")
                 for i, title in enumerate(("Conditional probability distribution", "Probability distribution",
                                            "List of probability distributions"))]
        self.assertEqual(candidate_pages(query, pages), [pages[2], pages[1]])
        page = parse_page("<h2>Types</h2><li>X</li><li>Y</li><li>D</li><li>2026</li>")
        self.assertEqual(list_from_page(page), [])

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

    def test_domain_context_does_not_pollute_lookup_or_link_selection(self):
        query = public_question(WritingRequest("Bahi Ml ma knsi vector database use hoti"))
        self.assertEqual(query.words, ("vector", "database"))
        self.assertEqual(query.context, ("machine", "learning"))
        self.assertEqual(query.intent, "list")
        beaker = Passage("50 ml vector illustration", "A glass beaker.", "https://example.test/beaker")
        database = Passage("Vector database", "Stores embeddings.", "https://example.test/database")
        self.assertEqual(candidate_pages(query, [beaker, database]), [database])
        self.assertEqual(related_sources(query, [beaker, database]).references[0][1], database.url)
        self.assertIsNone(related_sources(query, [beaker]))

    def test_context_split_generalizes_and_preserves_year_in_the_topic(self):
        roman = public_question(WritingRequest("Statistics mein konsi probability distributions use hoti hain?"))
        english = public_question(WritingRequest("Which queue systems are used in cloud computing?"))
        dated = public_question(WritingRequest("2026 mein konsi renewable energy technologies hain?"))
        self.assertEqual(roman.words, ("probability", "distributions"))
        self.assertEqual(roman.context, ("statistics",))
        self.assertEqual(english.words, ("queue", "systems"))
        self.assertEqual(english.context, ("cloud", "computing"))
        self.assertIn("2026", dated.words)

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
