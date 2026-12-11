from ..models import Order, Prediction


def prediction_data(prediction: Prediction) -> dict:
    return {
        "id": prediction.pk,
        "status": prediction.status,
        "risk_score": prediction.risk_score,
        "model_version": prediction.model_version or None,
        "created_at": prediction.created_at,
    }


def order_data(order: Order, *, include_predictions: bool = False) -> dict:
    data = {
        "id": str(order.pk),
        "purchase_date": order.purchase_date,
        "promised_delivery_date": order.promised_delivery_date,
        "item_count": order.item_count,
        "items_total_brl": format(order.items_total_brl, ".2f"),
        "freight_total_brl": format(order.freight_total_brl, ".2f"),
        "created_at": order.created_at,
    }
    if include_predictions:
        data["predictions"] = [prediction_data(record) for record in order.predictions.all()]
    return data
