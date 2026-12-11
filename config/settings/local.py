"""Settings for local development."""

from .base import *

DEBUG = True
SECRET_KEY = "django-insecure-python-course-local-development-key-only"
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]"]

MAILERS = {
    "default": {"BACKEND": "django.core.mail.backends.console.EmailBackend"},
}
