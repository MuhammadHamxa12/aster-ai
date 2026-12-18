import tempfile
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from . import freshness
from .prompt import WritingRequest


class FreshnessTests(TestCase):
    def setUp(self):
        freshness.live_release.cache_clear()
        self.addCleanup(freshness.live_release.cache_clear)
        self.laravel = freshness.PACKAGES[0]
        self.published = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()

    def test_roman_urdu_request_chooses_latest_stable_not_newest_patch_in_old_series(self):
        rows = [
            {"version": item, "time": self.published}
            for item in ("v12.77.0", "v14.0.0-beta1", "v13.46.0", "v13.9.0")
        ]
        with patch.object(freshness, "get_json", return_value={"packages": {"laravel/framework": rows}}) as lookup:
            result = freshness.current_answer(WritingRequest("Laravel ka current version knsa chal rha ha?"))
        self.assertIn("latest stable version **13.46.0** hai", result.text)
        self.assertIn("PKT", result.text)
        self.assertEqual(result.references[0][1], "https://packagist.org/packages/laravel/framework")
        lookup.assert_called_once_with(self.laravel.endpoint)

    def test_typo_routing_uses_each_products_own_registry(self):
        record = freshness.Release("99.2.1", self.published, self.published)
        with patch.object(freshness, "live_release", return_value=record) as lookup:
            for package in freshness.PACKAGES:
                for suffix in ("ka lastest relase kia aye ha?", "ka latset versoin kia chal rha?", "curent relese"):
                    with self.subTest(package=package.name, suffix=suffix):
                        result = freshness.current_answer(WritingRequest(f"{package.name} {suffix}"))
                        self.assertIn(record.version, result.text)
                        self.assertEqual(result.references[0][1], package.source)
                        self.assertEqual(lookup.call_args.args[:2], (package, None))

    def test_short_version_questions_and_typo_followups(self):
        record = freshness.Release("99.2.1", self.published, self.published)
        history = (("Django ka lastest relase kia aye ha?", "Previous reply"),)
        with patch.object(freshness, "live_release", return_value=record) as lookup:
            for question, key in (("Django latest", "Django"), ("FastAPI ka version kia hai?", "fastapi"),
                                  ("or php ka", "php"), ("aur lastest version?", "Django")):
                with self.subTest(question=question):
                    result = freshness.current_answer(WritingRequest(question, history))
                    self.assertIn(record.version, result.text)
                    self.assertEqual(lookup.call_args.args[0].key, key)

    def test_typo_correction_respects_other_tasks_and_identifiers(self):
        original = "Team/Relase my-lastest Widget.js was released"
        self.assertEqual(freshness.lookup_text(original), original)
        with patch.object(freshness, "live_release") as lookup:
            for question in ("Translate to Urdu: PHP lastest relase kia aye ha?", "Rewrite: PHP lastest relase",
                             "When was PHP 8.1.0 released?", "PHP version history", "lastest PHP news"):
                with self.subTest(question=question):
                    result = freshness.current_answer(WritingRequest(question))
                    self.assertFalse(result and result.references)
            lookup.assert_not_called()

    def test_followup_uses_previous_product_and_series_is_respected(self):
        job = WritingRequest("aur latest version?", (("Explain Laravel 12", "It is one Laravel series."),))
        release = freshness.Release("12.77.0", self.published, datetime.now(timezone.utc).isoformat())
        with patch.object(freshness, "live_release", return_value=release) as lookup:
            answer = freshness.current_answer(job)
        self.assertIn("12.x", answer.text)
        self.assertEqual(lookup.call_args.args[:2], (self.laravel, 12))

    def test_combined_request_verifies_both_products_in_question_order(self):
        php = freshness.packages_in("PHP")[0]
        date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%d %b %Y")
        responses = {
            self.laravel.endpoint: {"packages": {"laravel/framework": [{"version": "v13.46.0", "time": self.published}]}},
            php.endpoint: {
                "7": {"version": "7.4.33", "date": date},
                "8": {"version": "8.6.0", "date": date},
            },
        }
        with patch.object(freshness, "get_json", side_effect=responses.__getitem__):
            result = freshness.current_answer(WritingRequest("Laravel or php ka latest version kia chal rha?"))
        self.assertIn("Laravel Framework ka latest stable version **13.46.0**", result.text)
        self.assertIn("PHP ka latest stable version **8.6.0**", result.text)
        self.assertEqual([source[1] for source in result.references], [self.laravel.source, php.source])

    def test_named_php_followup_uses_version_intent_from_history(self):
        history = (("Laravel or php ka latest version kia chal rha?", "Laravel is 13.46.0."),)
        release = freshness.Release("8.6.0", self.published, datetime.now(timezone.utc).isoformat())
        with patch.object(freshness, "live_release", return_value=release) as lookup:
            result = freshness.current_answer(WritingRequest("or php ka", history))
        self.assertIn("PHP ka latest stable version **8.6.0**", result.text)
        self.assertNotIn("Laravel", result.text)
        self.assertEqual(lookup.call_args.args[0].key, "php")
        self.assertIsNone(freshness.current_answer(WritingRequest("or php ka")))

    def test_unverified_current_question_does_not_reuse_model_or_old_source(self):
        result = freshness.current_answer(WritingRequest("What is the weather today?"))
        self.assertIn("could not verify", result.text)
        self.assertEqual(result.references, ())
        self.assertIsNone(freshness.current_answer(WritingRequest("When was Laravel 13.46.0 released?")))
        self.assertIsNone(freshness.current_answer(WritingRequest("What is machine learning?")))

    def test_recent_snapshot_is_labelled_and_older_snapshots_expire(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "verified.json"
            with patch.object(freshness, "SNAPSHOT", snapshot), patch.object(
                freshness, "live_release", side_effect=freshness.RegistryUnavailable
            ):
                now = datetime.now(timezone.utc)
                row = freshness.Release("13.46.0", self.published, now.isoformat())
                snapshot.write_text(json.dumps({self.laravel.key: asdict(row)}), encoding="utf-8")
                job = WritingRequest("What is the latest Laravel version?")
                answer = freshness.current_answer(job)
                self.assertIn("last verified", answer.text)
                self.assertIn("13.46.0", answer.text)
                old = freshness.Release("12.0.0", self.published, (now - timedelta(days=2)).isoformat())
                snapshot.write_text(json.dumps({self.laravel.key: asdict(old)}), encoding="utf-8")
                answer = freshness.current_answer(job)
                self.assertIn("could not verify", answer.text)
                self.assertNotIn("12.0.0", answer.text)
