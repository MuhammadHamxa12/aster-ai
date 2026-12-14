import subprocess
import sys

from django.conf import settings
from django.core.management import BaseCommand, CommandError

from ml.translation.ollama_service import OllamaService, OllamaServiceError
from ml.translation.runtime import OllamaRuntime, default_runtime


class Command(BaseCommand):
    help = "Start the local chat workspace after verifying its Ollama model."

    def add_arguments(self, parser):
        parser.add_argument("addrport", nargs="?", default="127.0.0.1:8000")

    def handle(self, *args, addrport, **options):
        runtime = default_runtime()
        service = OllamaService()
        try:
            if isinstance(runtime, OllamaRuntime):
                service.require_model(runtime.base_url, runtime.label)
                self.stdout.write(f"Ollama model ready: {runtime.label}")
            server = subprocess.run([
                sys.executable, str(settings.BASE_DIR / "manage.py"), "runserver", addrport,
                "--noreload", "--verbosity", str(options["verbosity"]),
            ])
            if server.returncode:
                raise CommandError(f"Django exited with code {server.returncode}.")
        except OllamaServiceError as exc:
            raise CommandError(str(exc)) from exc
        except KeyboardInterrupt:
            pass
        finally:
            service.close()
