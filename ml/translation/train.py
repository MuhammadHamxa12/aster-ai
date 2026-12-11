"""Supervised fine-tuning of Qwen3 using a four-bit base model and LoRA."""

import argparse
import json
import random
from pathlib import Path

from .data import load_splits
from .prompt import CONTEXT_LENGTH, HF_MODEL


def encode_example(tokenizer, example, max_length, *, auto_source=False):
    messages = example.writing_request(auto_source=auto_source).messages()
    prefix = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    answer = tokenizer.encode(example.reference, add_special_tokens=False)
    if set(answer).intersection(tokenizer.all_special_ids):
        raise ValueError(f"{example.location}: reference contains a reserved model token.")
    answer.append(tokenizer.eos_token_id)
    tokens = prefix + answer
    if len(tokens) > max_length:
        raise ValueError(
            f"{example.location}: {len(tokens)} tokens exceeds --max-length={max_length}. "
            "Split the passage or increase --max-length."
        )
    return {"input_ids": tokens, "labels": [-100] * len(prefix) + answer}


def batch_examples(features, pad_token_id):
    import torch

    width = max(len(item["input_ids"]) for item in features)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for item in features:
        length = len(item["input_ids"])
        padding = width - length
        batch["input_ids"].append(item["input_ids"] + [pad_token_id] * padding)
        batch["attention_mask"].append([1] * length + [0] * padding)
        batch["labels"].append(item["labels"] + [-100] * padding)
    return {field: torch.tensor(values, dtype=torch.long) for field, values in batch.items()}


def fine_tune(args, splits):
    from functools import partial

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments, set_seed,
    )

    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training requires a CUDA-enabled PyTorch installation and NVIDIA GPU.")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Choose an empty output directory for this training run.")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)
    encoded = {}
    for name in ("train", "validation"):
        encoded[name] = [
            encode_example(tokenizer, example, args.max_length, auto_source=rng.random() < 0.5)
            for example in splits[name]
        ]
    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=quantization, dtype=compute_dtype, device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    model.print_trainable_parameters()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output),
            learning_rate=args.learning_rate,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.accumulation,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim="paged_adamw_8bit",
            bf16=bf16,
            fp16=not bf16,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            save_total_limit=2,
            prediction_loss_only=True,
            logging_steps=10,
            report_to=[],
            seed=args.seed,
        ),
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        data_collator=partial(batch_examples, pad_token_id=tokenizer.pad_token_id),
        processing_class=tokenizer,
    )
    train_result = trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", trainer.evaluate())
    trainer.save_state()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (args.output / "run_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/translation/artifacts/run"))
    parser.add_argument("--model", default=HF_MODEL)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true", help="Validate the JSONL splits without training.")
    args = parser.parse_args()
    if not 1 <= args.max_length <= CONTEXT_LENGTH or min(args.epochs, args.accumulation, args.learning_rate) <= 0:
        parser.error("Use positive training settings and a max length within the context limit.")
    try:
        splits = load_splits(args.data_dir)
        print(", ".join(f"{name}={len(rows)}" for name, rows in splits.items()), flush=True)
        if not args.check_only:
            fine_tune(args, splits)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
