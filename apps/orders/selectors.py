from .models import Order


def orders_for(owner):
    return Order.objects.filter(owner=owner)
