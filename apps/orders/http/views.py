import json
from functools import wraps
from uuid import UUID

from django.core.paginator import Paginator
from django.http import JsonResponse
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST, require_http_methods

from ..forms import OrderForm
from ..selectors import orders_for
from ..services import OrderRequestConflict, create_order, record_prediction
from .serialization import order_data, prediction_data


def authenticated(view):
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return JsonResponse({"detail": "Sign in to access orders."}, status=401)
        return view(request, *args, **kwargs)

    return wrapped


@require_http_methods(["GET", "POST"])
@authenticated
def orders(request):
    if request.method == "GET":
        page = Paginator(orders_for(request.user), 25).get_page(request.GET.get("page"))
        return JsonResponse(
            {
                "count": page.paginator.count,
                "page": page.number,
                "results": [order_data(order) for order in page],
            }
        )

    if request.content_type != "application/json":
        return JsonResponse({"detail": "Use application/json."}, status=415)
    try:
        body = json.loads(request.body)
    except ValueError:
        return JsonResponse({"detail": "Invalid JSON body."}, status=400)
    if not isinstance(body, dict):
        return JsonResponse({"detail": "The order must be a JSON object."}, status=400)

    form = OrderForm(body)
    unknown = body.keys() - form.fields.keys()
    if unknown:
        return JsonResponse({"detail": f"Unknown fields: {', '.join(sorted(unknown))}"}, status=400)
    if not form.is_valid():
        return JsonResponse({"errors": form.errors.get_json_data()}, status=400)

    key = request.headers.get("Idempotency-Key")
    try:
        request_key = UUID(key) if key is not None else None
    except ValueError:
        return JsonResponse({"detail": "Idempotency-Key must be a UUID."}, status=400)

    try:
        order, created = create_order(request.user, form.cleaned_data, request_key=request_key)
    except OrderRequestConflict as error:
        return JsonResponse({"detail": str(error)}, status=409)

    response = JsonResponse(order_data(order, include_predictions=True), status=201 if created else 200)
    if created:
        response["Location"] = reverse("orders:detail", args=[order.pk])
    return response


@require_GET
@authenticated
def order_detail(request, order_id):
    order = orders_for(request.user).filter(pk=order_id).first()
    if order is None:
        return JsonResponse({"detail": "Order not found."}, status=404)
    return JsonResponse(order_data(order, include_predictions=True))


@require_POST
@authenticated
def predict_order(request, order_id):
    order = orders_for(request.user).filter(pk=order_id).first()
    if order is None:
        return JsonResponse({"detail": "Order not found."}, status=404)
    return JsonResponse(prediction_data(record_prediction(order)), status=201)
