from django.urls import path

from . import views

app_name = "orders"

urlpatterns = [
    path("orders/", views.orders, name="collection"),
    path("orders/<uuid:order_id>/", views.order_detail, name="detail"),
    path("orders/<uuid:order_id>/predictions/", views.predict_order, name="predict"),
]
