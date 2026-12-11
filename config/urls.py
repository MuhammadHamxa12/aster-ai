from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("translate/", include("apps.translation.urls")),
    path("admin/", admin.site.urls),
    path("api/v1/", include("apps.orders.http.urls")),
]
