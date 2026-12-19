import json
import time
import uuid
from contextlib import closing
from datetime import timedelta

from django.db import IntegrityError, transaction
from django.db.models import Exists, F, OuterRef, Q
from django.http import Http404, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404
from django.utils import timezone
from django.utils.dateparse import parse_datetime
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods

from ml.translation.conversation import prepare_ollama, public_chat_query
from ml.translation.freshness import CurrentAnswer, current_answer
from ml.translation.knowledge import (
    DETAIL_FOLLOWUP, definition_answer, ground_question, language_is_roman, lesson_answer, roadmap_answer,
)
from ml.translation.live_sources import live_answer, web_query
from ml.translation.prompt import MAX_HISTORY_LENGTH, MAX_HISTORY_TURNS, WritingRequest
from ml.translation.rag import local_answer, unavailable_current
from ml.translation.release_notes import release_notes_answer
from ml.translation.runtime import (
    ModelError, OllamaRuntime, ScratchNoAnswer, ScratchRuntime, TransformersRuntime, checked_output, default_runtime,
)

from .models import Conversation, Project, Turn

PAGE_SIZE = 30


def verified_answer(job, runtime):
    if answer := release_notes_answer(job):
        return answer
    local = isinstance(runtime, (ScratchRuntime, TransformersRuntime))
    if local and (answer := lesson_answer(job) or roadmap_answer(job) or definition_answer(job)):
        return answer
    current = current_answer(job)
    if current and current.references:
        return current
    if not local:
        return current
    if answer := live_answer(job):
        return answer
    if not current and (answer := local_answer(job, runtime)):
        return answer
    return current or unavailable_current(job)


def prepare_reply(job, runtime):
    if isinstance(runtime, OllamaRuntime):
        return prepare_ollama(job, runtime)
    direct = verified_answer(job, runtime)
    return direct, job if direct else ground_question(job)


def generate_chat_answer(job, runtime):
    try:
        return CurrentAnswer(runtime.translate(job), job.references)
    except ScratchNoAnswer:
        roman = language_is_roman(job.text)
        if query := web_query(job):
            topic = " ".join(query.words)
            text = (f"Web search mein **{topic}** ke liye aisa source nahi mila jis se jawab verify ho sake."
                    if query.roman else f"Web search for **{topic}** returned no source I could verify an answer against.")
        elif DETAIL_FOLLOWUP.fullmatch(job.text.strip()):
            text = ("Kis topic ya point ki detail chahiye? Uska naam ya heading bhej do." if roman
                    else "Which topic or point should I expand? Send its name or heading.")
        else:
            text = ("Is sawal par mujhe reliable jawab nahi mila. Topic ya specific detail bata do taake main dobara dekh sakun."
                    if roman else "I couldn't find a reliable answer. Could you name the topic or the specific detail you need?")
        return CurrentAnswer(text)


def owner_key(request):
    if request.user.is_authenticated:
        return f"user:{request.user.pk}"
    if "tarjuma_workspace" not in request.session:
        request.session["tarjuma_workspace"] = uuid.uuid4().hex
    return request.session["tarjuma_workspace"]


def json_object(request):
    try:
        payload = json.loads(request.body)
    except (ValueError, UnicodeError):
        raise ValueError("Invalid JSON.") from None
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object.")
    return payload


def uuid_value(value):
    try:
        return uuid.UUID(str(value))
    except ValueError:
        raise ValueError("Invalid identifier.") from None


def required_name(value, maximum):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > maximum:
        raise ValueError(f"Enter a name between 1 and {maximum} characters.")
    return value.strip()


def error(message, status=400):
    return JsonResponse({"error": str(message)}, status=status)


def chat_json(chat):
    return {
        "id": str(chat.pk), "title": chat.title, "pinned": chat.pinned, "archived": chat.archived,
        "project": str(chat.project_id) if chat.project_id else None,
        "updated_at": chat.updated_at.isoformat(),
    }


def turn_json(turn, expiry=None):
    interrupted = (
        expiry is not None and turn.state == Turn.State.PENDING and turn.updated_at < timezone.now() - expiry
    )
    return {
        "id": turn.pk, "request_id": str(turn.request_id), "message": turn.message,
        "attempt": str(turn.attempt),
        "answer": turn.answer, "sources": turn.sources, "state": Turn.State.FAILED if interrupted else turn.state,
        "error": "The reply was interrupted." if interrupted else turn.error,
    }


def project_for(owner, value):
    return get_object_or_404(Project, pk=uuid_value(value), owner=owner) if value is not None else None


def reply_expiry(runtime):
    return timedelta(seconds=max(300, getattr(runtime, "timeout", 300)) + 60)


@never_cache
@require_http_methods(["GET", "POST"])
def chats(request):
    owner = owner_key(request)
    try:
        if request.method == "POST":
            data = json_object(request)
            project = project_for(owner, data.get("project"))
            chat = Conversation.objects.create(owner=owner, project=project)
            return JsonResponse({"chat": chat_json(chat)}, status=201)

        scope = request.GET.get("scope", "recent")
        if scope not in {"recent", "pinned", "archived", "project", "search"}:
            raise ValueError("Invalid chat view.")
        items = Conversation.objects.filter(owner=owner)
        if scope != "search":
            items = items.filter(archived=scope == "archived")
        if scope in {"recent", "pinned"}:
            items = items.filter(pinned=scope == "pinned")
        if scope == "project":
            items = items.filter(project=project_for(owner, request.GET.get("project")))
        query = request.GET.get("q", "").strip()[:120]
        if query:
            matched_turns = Turn.objects.filter(conversation=OuterRef("pk")).filter(
                Q(message__icontains=query) | Q(answer__icontains=query),
            )
            items = items.filter(Q(title__icontains=query) | Exists(matched_turns))
        cursor = request.GET.get("before")
        if cursor:
            stamp, _, identifier = cursor.partition("/")
            updated = parse_datetime(stamp)
            if not updated or not timezone.is_aware(updated):
                raise ValueError("Invalid chat cursor.")
            items = items.filter(Q(updated_at__lt=updated) | Q(updated_at=updated, pk__lt=uuid_value(identifier)))
        page = list(items.order_by("-updated_at", "-id")[:PAGE_SIZE + 1])
        next_cursor = f"{page[PAGE_SIZE - 1].updated_at.isoformat()}/{page[PAGE_SIZE - 1].pk}" if len(page) > PAGE_SIZE else None
        return JsonResponse({"chats": [chat_json(chat) for chat in page[:PAGE_SIZE]], "before": next_cursor})
    except ValueError as exc:
        return error(exc)


@never_cache
@require_http_methods(["GET", "PATCH", "DELETE"])
def chat_detail(request, chat_id):
    owner = owner_key(request)
    chat = get_object_or_404(Conversation, pk=chat_id, owner=owner)
    if request.method == "DELETE":
        chat.delete()
        return HttpResponse(status=204)
    try:
        if request.method == "PATCH":
            data = json_object(request)
            fields = []
            if "title" in data:
                chat.title = required_name(data["title"], 120)
                fields.append("title")
            for field in ("pinned", "archived"):
                if field in data:
                    if type(data[field]) is not bool:
                        raise ValueError(f"{field} must be true or false.")
                    setattr(chat, field, data[field])
                    fields.append(field)
            if "project" in data:
                chat.project = project_for(owner, data["project"])
                fields.append("project")
            if fields:
                chat.save(update_fields=fields)
            return JsonResponse({"chat": chat_json(chat)})

        turns = chat.turns.order_by("-id")
        before = request.GET.get("before")
        if before is not None:
            turns = turns.filter(pk__lt=int(before))
        page = list(turns[:PAGE_SIZE + 1])
        expiry = reply_expiry(default_runtime()) if any(turn.state == Turn.State.PENDING for turn in page) else None
        return JsonResponse({
            "chat": chat_json(chat),
            "turns": [turn_json(turn, expiry) for turn in reversed(page[:PAGE_SIZE])],
            "before": page[PAGE_SIZE - 1].pk if len(page) > PAGE_SIZE else None,
        })
    except ValueError as exc:
        return error(exc)


@never_cache
@require_http_methods(["GET", "POST"])
def projects(request):
    owner = owner_key(request)
    if request.method == "GET":
        return JsonResponse({"projects": list(Project.objects.filter(owner=owner).values("id", "name"))})
    try:
        name = required_name(json_object(request).get("name"), 80)
        project = Project.objects.create(owner=owner, name=name)
    except ValueError as exc:
        return error(exc)
    except IntegrityError:
        return error("A project with that name already exists.", 409)
    return JsonResponse({"project": {"id": project.pk, "name": project.name}}, status=201)


@require_http_methods(["PATCH", "DELETE"])
def project_detail(request, project_id):
    project = get_object_or_404(Project, pk=project_id, owner=owner_key(request))
    if request.method == "DELETE":
        project.delete()
        return HttpResponse(status=204)
    try:
        project.name = required_name(json_object(request).get("name"), 80)
        project.save(update_fields=["name"])
    except ValueError as exc:
        return error(exc)
    except IntegrityError:
        return error("A project with that name already exists.", 409)
    return JsonResponse({"project": {"id": project.pk, "name": project.name}})


def chat_request(chat, turn):
    previous = chat.turns.filter(pk__lt=turn.pk, state=Turn.State.COMPLETE).order_by("-id")[:MAX_HISTORY_TURNS]
    history = []
    remaining = MAX_HISTORY_LENGTH
    for item in previous:
        if len(item.message) >= remaining:
            break
        answer = item.answer[:remaining - len(item.message)]
        history.append((item.message, answer))
        remaining -= len(item.message) + len(answer)
    return WritingRequest(turn.message, tuple(reversed(history)))


def reserve_turn(chat, request_id, message, retry, expired):
    now = timezone.now()
    with transaction.atomic():
        active_chat = Conversation.objects.filter(pk=chat.pk, archived=False)
        if not active_chat.update(updated_at=F("updated_at")):
            raise Http404
        pending = chat.turns.filter(state=Turn.State.PENDING)
        pending.filter(updated_at__lt=now - expired).update(state=Turn.State.FAILED, error="The reply was interrupted.")
        turn = chat.turns.filter(request_id=request_id).first()
        if turn:
            if turn.message != message:
                raise ValueError("That request ID was already used for another message.")
            if not retry or turn.state != Turn.State.FAILED:
                return turn, False
            if chat.turns.filter(pk__gt=turn.pk).exists():
                raise ValueError("Only the latest failed reply can be retried. Send a fresh message instead.")
            turn.attempt = uuid.uuid4()
            turn.state = Turn.State.PENDING
            turn.error = ""
            turn.answer = ""
            turn.sources = []
            turn.save(update_fields=["attempt", "state", "error", "answer", "sources", "updated_at"])
            active_chat.update(updated_at=now)
            return turn, True
        turn = chat.turns.create(request_id=request_id, message=message)
        active_chat.update(updated_at=now)
        if chat.title == "Untitled chat" and not chat.turns.exclude(pk=turn.pk).exists():
            Conversation.objects.filter(pk=chat.pk, title="Untitled chat").update(
                title=" ".join(message.split())[:72],
            )
        return turn, True


def pending_attempt(turn):
    return Turn.objects.filter(pk=turn.pk, attempt=turn.attempt, state=Turn.State.PENDING)


def store_reply(turn, answer, failure="", references=(), *, complete_partial=False):
    turn.answer = answer
    turn.sources = [{"title": title, "url": url} for title, url, _ in references]
    turn.error = failure[:300]
    turn.state = Turn.State.FAILED if failure and not complete_partial else Turn.State.COMPLETE
    if pending_attempt(turn).update(
        answer=turn.answer, sources=turn.sources, error=turn.error, state=turn.state, updated_at=timezone.now(),
    ):
        return turn
    return Turn.objects.filter(pk=turn.pk).first()


def frame(event, **values):
    return json.dumps({"event": event, **values}, ensure_ascii=False) + "\n"


def stream_turn(runtime, job, chat, turn):
    parts = []
    checkpoint = 0.0
    finished = False
    try:
        yield frame("started", chat=chat_json(chat), turn=turn_json(turn))
        if ((isinstance(runtime, (ScratchRuntime, TransformersRuntime)) and web_query(job))
                or (isinstance(runtime, OllamaRuntime) and public_chat_query(job))):
            yield frame("checking_sources")
        verified, job = prepare_reply(job, runtime)
        if not verified and not callable(getattr(runtime, "stream_reply", None)):
            verified = generate_chat_answer(job, runtime)
        if verified:
            final = store_reply(turn, verified.text, references=verified.references)
            finished = True
            if final:
                yield frame("finished", turn=turn_json(final))
            return
        with closing(runtime.stream_reply(job)) as chunks:
            for delta in chunks:
                parts.append(delta)
                now = time.monotonic()
                if now - checkpoint >= 1:
                    if not pending_attempt(turn).update(answer="".join(parts), updated_at=timezone.now()):
                        break
                    checkpoint = now
                if delta:
                    yield frame("delta", text=delta)
        final = store_reply(turn, checked_output("".join(parts)), references=job.references)
        finished = True
        if final:
            yield frame("finished", turn=turn_json(final))
    except ModelError as exc:
        partial = "".join(parts).strip()
        truncated = bool(partial) and exc.status == 422
        final = store_reply(
            turn, partial, str(exc), job.references if truncated else (), complete_partial=truncated,
        )
        finished = True
        if final:
            yield frame("finished", turn=turn_json(final))
    finally:
        if not finished:
            pending_attempt(turn).update(
                answer="".join(parts).strip(), state=Turn.State.FAILED,
                error="The reply was interrupted.", updated_at=timezone.now(),
            )


@require_http_methods(["POST"])
def reply(request, chat_id):
    chat = get_object_or_404(Conversation, pk=chat_id, owner=owner_key(request), archived=False)
    runtime = default_runtime()
    try:
        data = json_object(request)
        message = WritingRequest.from_mapping({"message": data.get("message")}).text
        request_id = uuid_value(data.get("request_id"))
        turn, generate = reserve_turn(chat, request_id, message, data.get("retry") is True, reply_expiry(runtime))
    except ValueError as exc:
        return error(exc)
    except IntegrityError:
        return error("A reply is already being generated in this chat.", 409)
    chat.refresh_from_db()
    if generate and "application/x-ndjson" in request.headers.get("Accept", ""):
        job = chat_request(chat, turn)
        response = StreamingHttpResponse(stream_turn(runtime, job, chat, turn), content_type="application/x-ndjson")
        response["X-Accel-Buffering"] = "no"
        response["Cache-Control"] = "no-store"
        return response
    if generate:
        try:
            job = chat_request(chat, turn)
            verified, job = prepare_reply(job, runtime)
            if verified:
                turn = store_reply(turn, verified.text, references=verified.references)
            else:
                generated = generate_chat_answer(job, runtime)
                turn = store_reply(turn, generated.text, references=generated.references)
        except ModelError as exc:
            turn = store_reply(turn, "", str(exc))
        if turn is None:
            raise Http404
    chat = get_object_or_404(Conversation, pk=chat_id, owner=chat.owner)
    return JsonResponse({"chat": chat_json(chat), "turn": turn_json(turn)})


@require_http_methods(["POST"])
def stop_reply(request, chat_id):
    chat = get_object_or_404(Conversation, pk=chat_id, owner=owner_key(request))
    try:
        data = json_object(request)
        request_id = uuid_value(data.get("request_id"))
        attempt = uuid_value(data.get("attempt"))
    except ValueError as exc:
        return error(exc)
    turn = get_object_or_404(chat.turns, request_id=request_id)
    if turn.attempt == attempt:
        pending_attempt(turn).update(
            state=Turn.State.FAILED, error="Reply stopped.", updated_at=timezone.now(),
        )
        turn.refresh_from_db()
    return JsonResponse({"turn": turn_json(turn)})


@never_cache
@require_http_methods(["GET"])
def export(request, chat_id):
    chat = get_object_or_404(Conversation, pk=chat_id, owner=owner_key(request))
    lines = [f"# {chat.title}"]
    for turn in chat.turns.order_by("id").iterator():
        lines.extend(["## You", turn.message])
        if turn.state == Turn.State.COMPLETE:
            lines.extend(["## Aster AI", turn.answer])
            lines.extend(f"- [{source['title']}]({source['url']})" for source in turn.sources)
    response = HttpResponse("\n\n".join(lines), content_type="text/markdown; charset=utf-8")
    response["Content-Disposition"] = 'attachment; filename="aster-ai-chat.md"'
    return response
