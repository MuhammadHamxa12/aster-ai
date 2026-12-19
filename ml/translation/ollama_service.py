import atexit
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
PORTABLE_OLLAMA_URL = "http://127.0.0.1:11435"
PORTABLE = Path(__file__).resolve().parent / "artifacts" / "runtime"
PORTABLE_EXE = PORTABLE / "portable" / "ollama.exe"


def portable_model_available(model):
    name, _, tag = model.partition(":")
    manifest = PORTABLE / "models" / "manifests" / "registry.ollama.ai" / "library" / name / tag
    return os.name == "nt" and PORTABLE_EXE.is_file() and manifest.is_file()


class OllamaServiceError(Exception):
    pass


class OllamaService:
    def __init__(self):
        self._lock = threading.Lock()
        self._process = None

    def require_model(self, base_url, model):
        with self._lock:
            models = self._installed_models(base_url)
            if models is None:
                if base_url not in {DEFAULT_OLLAMA_URL, PORTABLE_OLLAMA_URL}:
                    raise OllamaServiceError("The configured Ollama server is unavailable.")
                if self._process is None or self._process.poll() is not None:
                    self._process = self._start(base_url)
                models = self._wait_for_local_server(base_url)
            if model.casefold() not in models:
                raise OllamaServiceError(
                    f"Model {model} is missing. Run `ollama pull {model}` against the configured server, then retry."
                )

    def close(self):
        with self._lock:
            process, self._process = self._process, None
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    @staticmethod
    def _installed_models(base_url):
        try:
            with urlopen(f"{base_url}/api/tags", timeout=2) as response:
                models = json.load(response)["models"]
            return {entry["name"].casefold() for entry in models}
        except HTTPError as exc:
            raise OllamaServiceError(f"Ollama model check returned HTTP {exc.code}.") from exc
        except (URLError, TimeoutError):
            return None
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise OllamaServiceError("Ollama returned an invalid model list.") from exc

    @staticmethod
    def _start(base_url):
        env = os.environ.copy()
        env["OLLAMA_HOST"] = urlparse(base_url).netloc
        if os.name == "nt" and PORTABLE_EXE.is_file():
            executable = PORTABLE_EXE
            env["OLLAMA_MODELS"] = str(PORTABLE / "models")
            env["OLLAMA_NO_CLOUD"] = "1"
            env["OLLAMA_NUM_PARALLEL"] = "1"
        else:
            executable = shutil.which("ollama")
            if executable is None and os.name == "nt" and env.get("LOCALAPPDATA"):
                candidate = Path(env["LOCALAPPDATA"]) / "Programs" / "Ollama" / "ollama.exe"
                if candidate.is_file():
                    executable = candidate
        if executable is None:
            raise OllamaServiceError("Ollama was not found. Install Ollama, then retry.")
        try:
            return subprocess.Popen([executable, "serve"], env=env)
        except OSError as exc:
            raise OllamaServiceError(f"Could not start Ollama: {exc}") from exc

    def _wait_for_local_server(self, base_url):
        for _ in range(30):
            try:
                models = self._installed_models(base_url)
            except OllamaServiceError as exc:
                # The new process may listen before its model directory is ready.
                if not isinstance(exc.__cause__, HTTPError) or exc.__cause__.code not in {500, 503}:
                    raise
                models = None
            if models is not None:
                return models
            if self._process.poll() is not None:
                raise OllamaServiceError(f"Ollama exited during startup (exit code {self._process.returncode}).")
            time.sleep(0.5)
        raise OllamaServiceError("Ollama did not respond after startup. Check the server logs and retry.")


local_service = OllamaService()
atexit.register(local_service.close)
