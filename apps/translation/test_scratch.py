import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.test import SimpleTestCase
from django.urls import reverse

from ml.translation.runtime import ModelError, ScratchRuntime, default_runtime
from ml.translation.scratch_model import (
    ASSISTANT, CONTEXT, END, FORMAT_VERSION, VOCABULARY, WIDTH, CharacterTransformer, byte_tokens,
)


class ScratchTests(SimpleTestCase):
    def setUp(self):
        default_runtime.cache_clear()
        self.addCleanup(default_runtime.cache_clear)

    def test_scratch_is_default_without_ollama(self):
        with patch.dict("os.environ", clear=True):
            runtime = default_runtime()
        self.assertIsInstance(runtime, ScratchRuntime)

    def test_uses_saved_weights_through_the_message_endpoint(self):
        model = CharacterTransformer(VOCABULARY, CONTEXT, np.random.default_rng(0), width=WIDTH)
        for weights in model.weights.values():
            weights.fill(0)
        # The fixture gives the assistant marker a single output byte, then predicts EOS.
        model.weights["embedding"][ASSISTANT, 0] = 1
        model.weights["output"][0, byte_tokens("4")[0]] = 30
        model.weights["bias"][END] = 15
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "weights.npz"
            np.savez(checkpoint, format_version=FORMAT_VERSION, **model.weights)
            with patch.dict("os.environ", {"TRANSLATION_BACKEND": "scratch", "ASTER_MODEL_CHECKPOINT": str(checkpoint)}):
                response = self.client.post(reverse("translation:translate"), {"message": "What is 2 + 2?"},
                                            content_type="application/json")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"answer": "4", "model": ScratchRuntime.label})

    def test_missing_weights_present_training_command(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = ScratchRuntime(Path(directory) / "absent.npz")
            with self.assertRaisesMessage(ModelError, "ml.translation.train_scratch"):
                runtime.prepare()
