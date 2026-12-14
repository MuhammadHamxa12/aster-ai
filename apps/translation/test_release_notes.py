import json
from unittest.mock import patch

from django.test import SimpleTestCase
from django.urls import reverse

from ml.translation.prompt import WritingRequest
from ml.translation.release_notes import lookup_notes, release_notes_answer


class ReleaseNotesTests(SimpleTestCase):
    def setUp(self):
        lookup_notes.cache_clear()
        self.addCleanup(lookup_notes.cache_clear)
        env = patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "1"})
        env.start()
        self.addCleanup(env.stop)

    @patch("ml.translation.release_notes.fetch_notes")
    def test_reported_roman_urdu_question_fetches_official_versioned_notes(self, fetch):
        fetch.return_value = (
            "## Support Policy\n### Unrelated heading\n\n## Laravel 13\n"
            "### Laravel AI SDK\nThe SDK supports text generation and embeddings.\n"
            "### JSON:API Resources\nIncludes JSON:API resource support.\n"
        )
        response = self.client.post(reverse("translation:translate"), {
            "message": "Bahi laravel 13 ma new kia features aye hain?",
        }, content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Laravel AI SDK", response.json()["answer"])
        self.assertNotIn("Unrelated heading", response.json()["answer"])
        self.assertEqual(response.json()["sources"][0]["url"], "https://laravel.com/docs/13.x/releases#laravel-13")
        fetch.assert_called_once_with("https://raw.githubusercontent.com/laravel/docs/13.x/releases.md")

    @patch("ml.translation.release_notes.fetch_notes")
    def test_public_repository_uses_exact_tag_and_rejects_wrong_version(self, fetch):
        fetch.side_effect = [json.dumps({"tag_name": "v2.1.0", "body": "- Incorrect release."}),
                             json.dumps({"tag_name": "2.0.0", "body": "- Add JSON export support."})]
        answer = release_notes_answer(WritingRequest("What changed in acme/widget v2.0.0?"))
        self.assertIn("JSON export", answer.text)
        self.assertNotIn("Incorrect", answer.text)
        self.assertEqual(answer.references[0][1], "https://github.com/acme/widget/releases/tag/2.0.0")
        self.assertEqual(fetch.call_args_list[0].args[0], "https://api.github.com/repos/acme/widget/releases/tags/v2.0.0")

    @patch("ml.translation.release_notes.fetch_notes")
    def test_patch_request_never_substitutes_major_series(self, fetch):
        fetch.side_effect = OSError()
        self.assertIsNone(release_notes_answer(WritingRequest("Laravel 13.2.1 release notes?")))
        self.assertTrue(all("/releases/tags/" in call.args[0] for call in fetch.call_args_list))

    @patch("ml.translation.release_notes.fetch_notes")
    def test_version_question_translation_and_offline_do_not_read_notes(self, fetch):
        for prompt in ("Laravel ka latest version kia hai?", "Translate Laravel 13 features to English"):
            self.assertIsNone(release_notes_answer(WritingRequest(prompt)))
        with patch.dict("os.environ", {"ASTER_LIVE_SOURCES": "0"}):
            self.assertIsNone(release_notes_answer(WritingRequest("Laravel 13 release notes?")))
        fetch.assert_not_called()
