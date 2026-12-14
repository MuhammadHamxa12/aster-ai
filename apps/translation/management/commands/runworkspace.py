import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen

from django.conf import settings
from django.core.management import BaseCommand, CommandError

from ml.translation.runtime import DEFAULT_OLLAMA_URL, OllamaRuntime, default_runtime


class Command(BaseCommand):
    help = "Start the local chat workspace after verifying its Ollama model."

    def add_arguments(self, parser):
        parser.add_argument("addrport", nargs="?", default="127.0.0.1:8000")

    def handle(self, *args, addrport, **options):
        runtime = default_runtime()
        process = None
        try:
            if isinstance(runtime, OllamaRuntime):
                models = self.installed_models(runtime.base_url)
                if models is None:
                    if runtime.base_url != DEFAULT_OLLAMA_URL:
                        raise CommandError("The configured Ollama server is unavailable.")
                    process = self.start_ollama()
                    models = self.wait_for_ollama(runtime.base_url, process)
                if runtime.label.casefold() not in models:
                    raise CommandError(
                        f"Model {runtime.label} is missing. With Ollama running, run "
                        f"`ollama pull {runtime.label}` against the configured server, then retry."
                    )
                self.stdout.write(f"Ollama model ready: {runtime.label}")
            server = subprocess.run([
                sys.executable, str(settings.BASE_DIR / "manage.py"), "runserver", addrport,
                "--noreload", "--verbosity", str(options["verbosity"]),
            ])
            if server.returncode:
                raise CommandError(f"Django exited with code {server.returncode}.")
        except KeyboardInterrupt:
            pass
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    @staticmethod
    def installed_models(base_url):
        try:
            with urlopen(f"{base_url}/api/tags", timeout=2) as response:
                models = json.load(response)["models"]
            return {entry["name"].casefold() for entry in models}
        except HTTPError as exc:
            raise CommandError(f"Ollama model check returned HTTP {exc.code}.") from exc
        except (URLError, TimeoutError):
            return None
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise CommandError("Ollama returned an invalid model list.") from exc

    @staticmethod
    def start_ollama():
        portable = settings.BASE_DIR / "ml" / "translation" / "artifacts" / "runtime"
        portable_exe = portable / "portable" / "ollama.exe"
        env = os.environ.copy()
        env["OLLAMA_HOST"] = urlparse(DEFAULT_OLLAMA_URL).netloc
        if os.name == "nt" and portable_exe.is_file():
            executable = portable_exe
            env.setdefault("OLLAMA_MODELS", str(portable / "models"))
            env.setdefault("OLLAMA_NO_CLOUD", "1")
        else:
            executable = shutil.which("ollama")
            if executable is None and os.name == "nt" and env.get("LOCALAPPDATA"):
                candidate = Path(env["LOCALAPPDATA"]) / "Programs" / "Ollama" / "ollama.exe"
                if candidate.is_file():
                    executable = candidate
        if executable is None:
            raise CommandError("Ollama was not found. Install Ollama, then run this command again.")
        try:
            return subprocess.Popen([executable, "serve"], env=env)
        except OSError as exc:
            raise CommandError(f"Could not start Ollama: {exc}") from exc

    def wait_for_ollama(self, base_url, process):
        for _ in range(30):
            models = self.installed_models(base_url)
            if models is not None:
                return models
            if process.poll() is not None:
                raise CommandError(f"Ollama exited during startup (exit code {process.returncode}).")
            time.sleep(0.5)
        raise CommandError("Ollama did not respond after startup. Check the server output above.")
