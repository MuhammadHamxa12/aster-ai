from django.contrib import admin

from .models import Order, Prediction


class PredictionInline(admin.TabularInline):
    model = Prediction
    fields = ["status", "risk_score", "model_version", "created_at"]
    readonly_fields = fields
    extra = 0
    can_delete = False

    def has_add_permission(self, request, obj=None):
        return False


@admin.register(Order)
class OrderAdmin(admin.ModelAdmin):
    list_display = ["id", "owner", "purchase_date", "promised_delivery_date", "created_at"]
    readonly_fields = [
        "id",
        "owner",
        "purchase_date",
        "promised_delivery_date",
        "item_count",
        "items_total_brl",
        "freight_total_brl",
        "created_at",
    ]
    inlines = [PredictionInline]

    def has_add_permission(self, request):
        return False
