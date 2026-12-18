import json
from datetime import timedelta
from unittest.mock import Mock, patch
from uuid import uuid4

from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone

from ml.translation.freshness import live_release
from ml.translation.runtime import ModelError, ScratchRuntime

from .models import Conversation, Turn


class WorkspaceTests(TestCase):
    def setUp(self):
        self.chat_list = reverse("translation:chats")
        self.project_list = reverse("translation:projects")
        self.runtime = Mock(timeout=300)
        self.runtime.translate.return_value = "I can help with that."
        self.runtime.label = "test-model"
        patcher = patch("apps.translation.workspace.default_runtime", return_value=self.runtime)
        patcher.start()
        self.addCleanup(patcher.stop)

    def request(self, method, url, data, *, client=None):
        return getattr(client or self.client, method)(url, data, content_type="application/json")

    def make_chat(self, project=None):
        response = self.request("post", self.chat_list, {"project": project})
        self.assertEqual(response.status_code, 201)
        return response.json()["chat"]["id"]

    def send(self, chat, message, request_id=None, retry=False):
        return self.request("post", reverse("translation:reply", args=[chat]), {
            "message": message, "request_id": str(request_id or uuid4()), "retry": retry,
        })

    def test_misspelled_release_questions_in_one_chat_use_official_source(self):
        live_release.cache_clear()
        self.addCleanup(live_release.cache_clear)
        chat = self.make_chat()
        data = {"8": {"version": "8.9.42", "date": "01 Feb 2025"}}
        with (
            patch("apps.translation.workspace.default_runtime", return_value=ScratchRuntime()),
            patch("ml.translation.freshness.get_json", return_value=data) as lookup,
            patch("apps.translation.workspace.live_answer") as web,
            patch("apps.translation.workspace.local_answer") as local,
        ):
            for question in ("Php k lastest relase kia aye ha?", "php ka lastest version kia chal rha?"):
                turn = self.send(chat, question).json()["turn"]
                self.assertEqual(turn["message"], question)
                self.assertIn("8.9.42", turn["answer"])
                self.assertEqual(turn["sources"][0]["url"], "https://www.php.net/downloads.php")
            lookup.assert_called_with("https://www.php.net/releases/index.php?json")
            web.assert_not_called()
            local.assert_not_called()

    def test_persistent_context_idempotency_and_search(self):
        chat = self.make_chat()
        request_id = uuid4()
        first = self.send(chat, "Help me prepare the quarterly notes.", request_id).json()
        again = self.send(chat, "Help me prepare the quarterly notes.", request_id).json()
        self.assertEqual(first, again)
        self.assertEqual(self.runtime.translate.call_count, 1)
        self.send(chat, "Make it more concise.")
        self.assertEqual(
            self.runtime.translate.call_args.args[0].history,
            (("Help me prepare the quarterly notes.", "I can help with that."),),
        )
        detail = self.client.get(reverse("translation:chat_detail", args=[chat])).json()
        self.assertEqual(detail["chat"]["title"], "Help me prepare the quarterly notes.")
        self.assertEqual(len(detail["turns"]), 2)
        search = self.client.get(self.chat_list, {"scope": "search", "q": "more concise"}).json()
        self.assertEqual([item["id"] for item in search["chats"]], [chat])
        export = self.client.get(reverse("translation:export", args=[chat]))
        self.assertContains(export, "Make it more concise.")

    def test_project_pin_archive_and_session_isolation(self):
        project = self.request("post", self.project_list, {"name": "ML study"}).json()["project"]["id"]
        chat = self.make_chat(project)
        detail = reverse("translation:chat_detail", args=[chat])
        self.request("patch", detail, {"pinned": True, "title": "Study notes"})
        self.assertEqual(len(self.client.get(self.chat_list, {"scope": "pinned"}).json()["chats"]), 1)
        self.assertEqual(len(self.client.get(self.chat_list, {"scope": "project", "project": project}).json()["chats"]), 1)
        self.request("patch", detail, {"archived": True})
        self.assertEqual(self.client.get(self.chat_list, {"scope": "pinned"}).json()["chats"], [])
        self.assertEqual(len(self.client.get(self.chat_list, {"scope": "archived"}).json()["chats"]), 1)
        other = Client()
        self.assertEqual(other.get(detail).status_code, 404)
        self.assertEqual(other.get(self.project_list).json()["projects"], [])
        self.assertEqual(self.request("post", self.chat_list, {"project": project}, client=other).status_code, 404)
        self.client.delete(reverse("translation:project_detail", args=[project]))
        self.assertIsNone(self.client.get(detail).json()["chat"]["project"])
        self.assertEqual(self.client.delete(detail).status_code, 204)
        self.assertFalse(Conversation.objects.filter(pk=chat).exists())

    def test_failed_reply_can_be_retried_once_and_recovers_expired_work(self):
        chat = self.make_chat()
        request_id = uuid4()
        self.runtime.translate.side_effect = ModelError("Model temporarily unavailable.")
        self.assertEqual(self.send(chat, "Hello", request_id).json()["turn"]["state"], "failed")
        self.runtime.translate.side_effect = None
        self.assertEqual(self.send(chat, "Hello", request_id, retry=True).json()["turn"]["state"], "complete")
        stale = Turn.objects.create(conversation_id=chat, request_id=uuid4(), message="Another question")
        self.assertEqual(self.send(chat, "Overlapping request").status_code, 409)
        Turn.objects.filter(pk=stale.pk).update(updated_at=timezone.now() - timedelta(minutes=10))
        detail = self.client.get(reverse("translation:chat_detail", args=[chat])).json()
        self.assertEqual(detail["turns"][-1]["state"], "failed")
        response = self.send(chat, stale.message, stale.request_id, retry=True)
        self.assertEqual(response.json()["turn"]["id"], stale.pk)
        self.assertEqual(response.json()["turn"]["state"], "complete")

    def test_stream_persists_answer_and_reference(self):
        chat = self.make_chat()
        self.runtime.stream_reply.return_value = (part for part in ["Machine learning ", "learns from data."])
        response = self.client.post(
            reverse("translation:reply", args=[chat]),
            {"message": "Machine Learning kia ha?", "request_id": str(uuid4())},
            content_type="application/json", HTTP_ACCEPT="application/x-ndjson",
        )
        self.assertTrue(response.streaming)
        events = [json.loads(chunk) for chunk in response.streaming_content]
        self.assertEqual([event["event"] for event in events], ["started", "delta", "delta", "finished"])
        result = events[-1]["turn"]
        self.assertEqual(result["answer"], "Machine learning learns from data.")
        self.assertTrue(result["sources"][0]["url"].startswith("https://developers.google.com/"))
        saved = Turn.objects.get(conversation_id=chat)
        self.assertEqual(saved.sources, result["sources"])
        self.assertEqual(saved.state, Turn.State.COMPLETE)

    def test_stop_keeps_partial_text_and_prevents_late_stream_writes(self):
        chat = self.make_chat()
        self.runtime.stream_reply.return_value = (part for part in ["First part. ", "Late answer."])
        response = self.client.post(
            reverse("translation:reply", args=[chat]),
            {"message": "Tell me something useful.", "request_id": str(uuid4())},
            content_type="application/json", HTTP_ACCEPT="application/x-ndjson",
        )
        chunks = iter(response.streaming_content)
        turn = json.loads(next(chunks))["turn"]
        self.assertEqual(json.loads(next(chunks))["event"], "delta")
        stopped = self.request("post", reverse("translation:stop_reply", args=[chat]), {
            "request_id": turn["request_id"], "attempt": turn["attempt"],
        })
        self.assertEqual(stopped.json()["turn"]["state"], "failed")
        list(chunks)
        saved = Turn.objects.get(conversation_id=chat)
        self.assertEqual(saved.answer, "First part. ")
        self.assertEqual(saved.error, "Reply stopped.")

    def test_fresh_release_reply_bypasses_the_model_and_static_passages(self):
        chat = self.make_chat()
        from ml.translation.freshness import Release

        verified = (timezone.now() - timedelta(hours=1)).isoformat()
        with patch("ml.translation.freshness.live_release", return_value=Release("13.46.0", verified, verified)):
            response = self.client.post(
                reverse("translation:reply", args=[chat]),
                {"message": "Laravel ka current version knsa chal rha ha?", "request_id": str(uuid4())},
                content_type="application/json", HTTP_ACCEPT="application/x-ndjson",
            )
            events = [json.loads(chunk) for chunk in response.streaming_content]
        self.assertEqual([event["event"] for event in events], ["started", "finished"])
        result = events[-1]["turn"]
        self.assertIn("13.46.0", result["answer"])
        self.assertEqual(result["sources"][0]["url"], "https://packagist.org/packages/laravel/framework")
        self.runtime.stream_reply.assert_not_called()
        self.runtime.translate.assert_not_called()
        self.assertEqual(Turn.objects.get(conversation_id=chat).answer, result["answer"])

    def test_history_and_sidebar_are_paginated(self):
        chat = self.make_chat()
        owner = Conversation.objects.get(pk=chat).owner
        Conversation.objects.bulk_create([Conversation(owner=owner, title=f"Chat {i}") for i in range(31)])
        Turn.objects.bulk_create([
            Turn(conversation_id=chat, request_id=uuid4(), message=str(i), state=Turn.State.COMPLETE)
            for i in range(35)
        ])
        first = self.client.get(self.chat_list).json()
        second = self.client.get(self.chat_list, {"before": first["before"]}).json()
        self.assertEqual(len(first["chats"]), 30)
        self.assertEqual(len(second["chats"]), 2)
        self.assertFalse({item["id"] for item in first["chats"]} & {item["id"] for item in second["chats"]})
        detail = reverse("translation:chat_detail", args=[chat])
        recent = self.client.get(detail).json()
        earlier = self.client.get(detail, {"before": recent["before"]}).json()
        self.assertEqual([item["message"] for item in earlier["turns"]], ["0", "1", "2", "3", "4"])
        self.assertEqual(recent["turns"][0]["message"], "5")
