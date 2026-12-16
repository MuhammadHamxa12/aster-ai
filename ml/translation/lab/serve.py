"""Optional loopback FastAPI service. Models and file paths are server settings."""
import os
from secrets import compare_digest
from typing import Literal
from threading import Lock

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

from .feedback import LABELS, policy_scores

app = FastAPI(title="Aster local inference", docs_url=None, redoc_url=None)
lock = Lock()
loaded = None


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=400)


class Intent(BaseModel):
    intent: Literal["pricing", "support", "unsubscribe"]
    experimental: bool = True


def authorize(authorization: str = Header(default="")):
    secret = os.getenv("ASTER_LAB_TOKEN")
    if not secret or not compare_digest(authorization.encode(), ("Bearer " + secret).encode()):
        raise HTTPException(401, "A valid service token is required.")


@app.post("/intent", response_model=Intent, dependencies=[Depends(authorize)])
def classify(message: Message):
    global loaded
    with lock, torch.no_grad():
        if loaded is None:
            from peft import PeftModel

            path = os.environ["ASTER_LAB_MODEL"]
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
            loaded = PeftModel.from_pretrained(model, os.environ["ASTER_LAB_INTENT"], local_files_only=True).eval(), tokenizer
        model, tokenizer = loaded
        from .feedback import prompts

        rows = [(message.text, None)]
        if len(tokenizer.encode(prompts(rows)[0])) > model.config.max_position_embeddings:
            raise HTTPException(422, "Input exceeds model context.")
        index = policy_scores(model, tokenizer, rows).argmax(-1).item()
        return Intent(intent=LABELS[index])
