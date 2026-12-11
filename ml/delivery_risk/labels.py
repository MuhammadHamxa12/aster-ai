from .sources import Order


def late_delivery_label(order: Order) -> int | None:
    if order.status != "delivered" or order.delivered_date is None or order.promised_date is None:
        return None
    if order.delivered_date < order.purchase_date:
        return None

    return int(order.delivered_date > order.promised_date)
