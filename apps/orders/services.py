import logging

from .integrations.delivery_risk import InferenceUnavailable, get_risk_estimate
from .models import Order, Prediction

logger = logging.getLogger(__name__)


class OrderRequestConflict(Exception):
    """An idempotency key was reused for a different order."""


def create_order(owner, values, *, request_key=None):
    if request_key is None:
        order = Order.objects.create(owner=owner, **values)
        created = True
    else:
        order, created = Order.objects.get_or_create(
            owner=owner, request_key=request_key, defaults=values
        )
        if not created and any(getattr(order, field) != value for field, value in values.items()):
            raise OrderRequestConflict("The idempotency key already belongs to a different order.")

    if created:
        record_prediction(order)
    return order, created


def record_prediction(order: Order) -> Prediction:
    features = {
        "purchase_weekday": order.purchase_date.weekday(),
        "promised_lead_days": (order.promised_delivery_date - order.purchase_date).days,
        "item_count": order.item_count,
        "items_total_brl": float(order.items_total_brl),
        "freight_total_brl": float(order.freight_total_brl),
    }
    try:
        estimate = get_risk_estimate(features)
    except InferenceUnavailable as error:
        logger.warning("Delivery risk unavailable for order %s: %s", order.pk, error)
        return Prediction.objects.create(order=order, status=Prediction.Status.UNAVAILABLE)

    return Prediction.objects.create(
        order=order,
        status=Prediction.Status.SUCCEEDED,
        risk_score=estimate.score,
        model_version=estimate.model_version,
    )
