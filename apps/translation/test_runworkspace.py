import io
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from django.core.management import CommandError, call_command
from django.test import SimpleTestCase

from ml.translation.ollama_service import DEFAULT_OLLAMA_URL, PORTABLE_OLLAMA_URL, OllamaService
from ml.translation.prompt import OLLAMA_MODEL
from ml.translation.runtime import OllamaRuntime, ScratchRuntime


COMMAND = "apps.translation.management.commands.runworkspace"
SERVICE = "ml.translation.ollama_service.OllamaService"


class RunWorkspaceTests(SimpleTestCase):
    def setUp(self):
        self.runtime = OllamaRuntime("test-model", DEFAULT_OLLAMA_URL, 5)
        runtime = patch(f"{COMMAND}.default_runtime", return_value=self.runtime)
        runtime.start()
        self.addCleanup(runtime.stop)

    @patch(f"{COMMAND}.subprocess.run")
    @patch(f"{SERVICE}._installed_models", return_value={OLLAMA_MODEL.casefold()})
    @patch(f"{COMMAND}.portable_model_available", return_value=True)
    def test_portable_model_uses_separate_port_unless_backend_is_explicit(self, available, models, django):
        django.return_value.returncode = 0
        scratch = ScratchRuntime()
        with patch(f"{COMMAND}.default_runtime", return_value=scratch), patch.dict("os.environ", clear=True):
            call_command("runworkspace")
            models.assert_called_once_with(PORTABLE_OLLAMA_URL)
            env = django.call_args.kwargs["env"]
            self.assertEqual(env["TRANSLATION_OLLAMA_URL"], PORTABLE_OLLAMA_URL)
            self.assertEqual(env["TRANSLATION_BACKEND"], "ollama")
            self.assertEqual(env["TRANSLATION_OLLAMA_MODEL"], OLLAMA_MODEL)
            with patch.dict("os.environ", {"TRANSLATION_BACKEND": "scratch"}), patch.object(scratch, "prepare"):
                call_command("runworkspace")
                self.assertEqual(django.call_args.kwargs["env"]["TRANSLATION_BACKEND"], "scratch")
                self.assertEqual(models.call_count, 1)

    @patch(f"{COMMAND}.subprocess.run")
    @patch(f"{SERVICE}._start")
    @patch(f"{SERVICE}._installed_models", return_value={"test-model"})
    def test_reuses_running_ollama(self, models, start, django):
        django.return_value.returncode = 0
        call_command("runworkspace", "127.0.0.1:8005")
        models.assert_called_once_with(DEFAULT_OLLAMA_URL)
        start.assert_not_called()
        self.assertIn("127.0.0.1:8005", django.call_args.args[0])

    @patch("ml.translation.ollama_service.time.sleep")
    @patch("ml.translation.ollama_service.urlopen")
    def test_startup_retries_temporary_model_list_errors(self, request, sleep):
        service = OllamaService()
        service._process = Mock()
        service._process.poll.return_value = None
        request.side_effect = [
            HTTPError(PORTABLE_OLLAMA_URL, 500, "starting", {}, None),
            io.BytesIO(b'{"models":[{"name":"ready"}]}'),
        ]
        self.assertEqual(service._wait_for_local_server(PORTABLE_OLLAMA_URL), {"ready"})
        sleep.assert_called_once()

    @patch(f"{COMMAND}.subprocess.run")
    @patch(f"{SERVICE}._start")
    @patch(f"{SERVICE}._installed_models", side_effect=[None, {"test-model"}])
    def test_starts_offline_ollama_and_cleans_up_after_django_error(self, models, start, django):
        process = Mock()
        process.poll.return_value = None
        start.return_value = process
        django.return_value.returncode = 1
        with self.assertRaisesMessage(CommandError, "Django exited with code 1"):
            call_command("runworkspace")
        self.assertEqual(models.call_count, 2)
        start.assert_called_once()
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=5)

    @patch(f"{COMMAND}.subprocess.run")
    @patch(f"{SERVICE}._installed_models", return_value=set())
    def test_stops_before_django_when_model_is_missing(self, models, django):
        with self.assertRaisesMessage(CommandError, "ollama pull test-model"):
            call_command("runworkspace")
        django.assert_not_called()
