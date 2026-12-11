import uuid

from django.db import models


class Project(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.CharField(max_length=96)
    name = models.CharField(max_length=80)

    class Meta:
        ordering = ["name", "id"]
        constraints = [
            models.UniqueConstraint(fields=["owner", "name"], name="tarjuma_unique_project_name"),
        ]


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.CharField(max_length=96)
    project = models.ForeignKey(Project, null=True, blank=True, on_delete=models.SET_NULL)
    title = models.CharField(max_length=120, default="Untitled chat")
    pinned = models.BooleanField(default=False)
    archived = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(fields=["owner", "archived", "pinned", "-updated_at", "-id"], name="tarjuma_chat_recent"),
            models.Index(fields=["owner", "project", "-updated_at", "-id"], name="tarjuma_chat_project"),
        ]


class Turn(models.Model):
    class State(models.TextChoices):
        PENDING = "pending", "Pending"
        COMPLETE = "complete", "Complete"
        FAILED = "failed", "Failed"

    conversation = models.ForeignKey(Conversation, related_name="turns", on_delete=models.CASCADE)
    request_id = models.UUIDField()
    attempt = models.UUIDField(default=uuid.uuid4, editable=False)
    message = models.TextField()
    answer = models.TextField(blank=True)
    sources = models.JSONField(default=list, blank=True)
    error = models.CharField(max_length=300, blank=True)
    state = models.CharField(max_length=8, choices=State, default=State.PENDING)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["conversation", "request_id"], name="tarjuma_unique_turn_request"),
            models.UniqueConstraint(
                fields=["conversation"], condition=models.Q(state="pending"), name="tarjuma_one_pending_turn",
            ),
        ]
        indexes = [models.Index(fields=["conversation", "-id"], name="tarjuma_turn_history")]
