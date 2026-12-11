from uuid import uuid4

from django.conf import settings
from django.db import models


class Order(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    request_key = models.UUIDField(null=True, editable=False)
    purchase_date = models.DateField()
    promised_delivery_date = models.DateField()
    item_count = models.PositiveIntegerField()
    items_total_brl = models.DecimalField(max_digits=12, decimal_places=2)
    freight_total_brl = models.DecimalField(max_digits=12, decimal_places=2)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        constraints = [
            models.UniqueConstraint(fields=["owner", "request_key"], name="unique_order_request"),
            models.CheckConstraint(
                condition=models.Q(promised_delivery_date__gte=models.F("purchase_date")),
                name="order_promise_on_or_after_purchase",
            ),
            models.CheckConstraint(
                condition=models.Q(item_count__gte=1, items_total_brl__gte=0, freight_total_brl__gte=0),
                name="order_valid_item_count_and_totals",
            ),
        ]
