import json
import os

from django.http import JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_POST

from ml.translation.knowledge import ground_question
from ml.translation.prompt import MAX_TEXT_LENGTH, TranslationRequest, WritingRequest
from ml.translation.runtime import ModelError, ScratchRuntime, TransformersRuntime, default_runtime
from .workspace import generate_chat_answer, owner_key, verified_answer


@never_cache
@require_GET
def order_record(request, order_id):
    """Read only the signed-in customer's own record, outside model prompts and web search."""
    from apps.orders.selectors import orders_for

    if not request.user.is_authenticated:
        return JsonResponse({"error": "Sign in to view orders."}, status=401)
    order = get_object_or_404(orders_for(request.user), pk=order_id)
    return JsonResponse({
        "order_id": order.pk, "item_count": order.item_count,
        "promised_delivery_date": order.promised_delivery_date, "refund_status": "unknown",
    })


@require_GET
def workspace(request):
    owner_key(request)
    runtime = default_runtime()
    return render(
        request,
        "translation/workspace.html",
        {
            "model_label": runtime.label,
            "max_length": MAX_TEXT_LENGTH,
            "local_model": runtime.is_local,
            "web_enabled": isinstance(runtime, (ScratchRuntime, TransformersRuntime))
                           and os.getenv("ASTER_LIVE_SOURCES", "1") == "1",
        },
    )


@require_POST
def translate(request):
    if request.content_type != "application/json":
        return JsonResponse({"error": "Send the request as JSON."}, status=415)
    try:
        payload = json.loads(request.body)
        chat_request = isinstance(payload, dict) and "message" in payload
        job = WritingRequest.from_mapping(payload) if chat_request else TranslationRequest.from_mapping(payload)
    except (json.JSONDecodeError, UnicodeError):
        return JsonResponse({"error": "Invalid JSON."}, status=400)
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    runtime = default_runtime()
    if chat_request and (verified := verified_answer(job, runtime)):
        return JsonResponse({
            "answer": verified.text, "model": runtime.label,
            "sources": [{"title": title, "url": url} for title, url, _ in verified.references],
        })
    try:
        if chat_request:
            answer = generate_chat_answer(ground_question(job), runtime)
            payload = {"answer": answer.text, "model": runtime.label}
            if answer.references:
                payload["sources"] = [{"title": t, "url": u} for t, u, _ in answer.references]
            return JsonResponse(payload)
        result = runtime.translate(job)
    except ModelError as exc:
        return JsonResponse({"error": str(exc)}, status=exc.status)
    return JsonResponse({"translation": result, "model": runtime.label})
