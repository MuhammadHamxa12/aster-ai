from unittest.mock import Mock, patch

from django.core.management import CommandError, call_command
from django.test import SimpleTestCase

from ml.translation.ollama_service import DEFAULT_OLLAMA_URL
from ml.translation.runtime import OllamaRuntime


COMMAND = "apps.translation.management.commands.runworkspace"
SERVICE = "ml.translation.ollama_service.OllamaService"


class RunWorkspaceTests(SimpleTestCase):
    def setUp(self):
        self.runtime = OllamaRuntime("test-model", DEFAULT_OLLAMA_URL, 5)
        runtime = patch(f"{COMMAND}.default_runtime", return_value=self.runtime)
        runtime.start()
        self.addCleanup(runtime.stop)

    @patch(f"{COMMAND}.subprocess.run")
    @patch(f"{SERVICE}._start")
    @patch(f"{SERVICE}._installed_models", return_value={"test-model"})
    def test_reuses_running_ollama(self, models, start, django):
        django.return_value.returncode = 0
        call_command("runworkspace", "127.0.0.1:8005")
        models.assert_called_once_with(DEFAULT_OLLAMA_URL)
        start.assert_not_called()
        self.assertIn("127.0.0.1:8005", django.call_args.args[0])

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
