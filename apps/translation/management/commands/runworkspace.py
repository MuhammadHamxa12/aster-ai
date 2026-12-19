import os
import subprocess
import sys

from django.conf import settings
from django.core.management import BaseCommand, CommandError

from ml.translation.ollama_service import (
    PORTABLE_OLLAMA_URL, OllamaService, OllamaServiceError, portable_model_available,
)
from ml.translation.prompt import OLLAMA_MODEL
from ml.translation.runtime import ModelError, OllamaRuntime, ScratchRuntime, default_runtime


class Command(BaseCommand):
    help = "Start the local chat workspace after verifying its configured model."

    def add_arguments(self, parser):
        parser.add_argument("addrport", nargs="?", default="127.0.0.1:8000")

    def handle(self, *args, addrport, **options):
        runtime = default_runtime()
        service = OllamaService()
        try:
            env = os.environ.copy()
            if (isinstance(runtime, ScratchRuntime) and "TRANSLATION_BACKEND" not in env
                    and portable_model_available(OLLAMA_MODEL)):
                # The desktop app can own 11434 and have a completely separate
                # model directory. Keep the bundled model on loopback only.
                env.update(TRANSLATION_BACKEND="ollama", TRANSLATION_OLLAMA_URL=PORTABLE_OLLAMA_URL,
                           TRANSLATION_OLLAMA_MODEL=OLLAMA_MODEL)
                runtime = OllamaRuntime(OLLAMA_MODEL, PORTABLE_OLLAMA_URL, 300)
            if isinstance(runtime, ScratchRuntime):
                env.setdefault("OPENBLAS_NUM_THREADS", "1")
                runtime.prepare()
                self.stdout.write(f"Local model ready: {runtime.label}")
            if isinstance(runtime, OllamaRuntime):
                service.require_model(runtime.base_url, runtime.label)
                self.stdout.write(f"Ollama model ready: {runtime.label}")
            server = subprocess.run([
                sys.executable, str(settings.BASE_DIR / "manage.py"), "runserver", addrport,
                "--noreload", "--verbosity", str(options["verbosity"]),
            ], env=env)
            if server.returncode:
                raise CommandError(f"Django exited with code {server.returncode}.")
        except (ModelError, OllamaServiceError) as exc:
            raise CommandError(str(exc)) from exc
        except KeyboardInterrupt:
            pass
        finally:
            service.close()
