from django.db import models

from .order import Order


class Prediction(models.Model):
    class Status(models.TextChoices):
        SUCCEEDED = "succeeded", "Succeeded"
        UNAVAILABLE = "unavailable", "Unavailable"

    order = models.ForeignKey(Order, on_delete=models.CASCADE, related_name="predictions")
    status = models.CharField(max_length=16, choices=Status)
    risk_score = models.FloatField(null=True)
    model_version = models.CharField(max_length=100, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        constraints = [
            models.CheckConstraint(
                condition=(
                    (
                        models.Q(
                            status="succeeded",
                            risk_score__isnull=False,
                            risk_score__gte=0,
                            risk_score__lte=1,
                        )
                        & ~models.Q(model_version="")
                    )
                    | models.Q(status="unavailable", risk_score__isnull=True, model_version="")
                ),
                name="prediction_result_matches_status",
            ),
        ]
