"""Train from random weights, continue pretraining or fit an assistant with PEFT."""
import argparse
import json
import math
from functools import partial
from pathlib import Path

import torch
from peft import LoraConfig, PrefixTuningConfig, PromptTuningConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from ..train import batch_examples
from .corpus import ROOT, build_data, chunks, encode_chat, tokenizer_for
from .models import FAMILIES, causal


def adapt(model, mode):
    if mode == "full":
        return model
    if mode == "lora":
        config = LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", r=4, lora_alpha=8, lora_dropout=.05)
    elif mode == "prefix":
        config = PrefixTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=8)
    elif mode == "prompt":
        config = PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=8)
    else:
        raise ValueError("Unsupported adaptation")
    return get_peft_model(model, config)


@torch.no_grad()
def token_loss(trainer, encoded):
    """Sum losses across non-padding answer tokens before computing perplexity."""
    model = trainer.model_wrapped.eval()
    totals = []
    for batch in trainer.get_test_dataloader(encoded):
        labels = batch.pop("labels")
        outputs = model(**batch)
        # Prompt tuning can prepend virtual states without corresponding targets.
        logits = outputs.logits[:, -labels.size(1):-1].float()
        targets = labels[:, 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        stats = torch.stack((loss.sum(1), targets.ne(-100).sum(1)), dim=1)
        totals.append(trainer.accelerator.gather_for_metrics(stats).double().cpu())
    nll, tokens = torch.cat(totals).sum(0).tolist()
    return nll / tokens, int(tokens)


def train_stage(model, tok, train_rows, validation, directory, args, *, resume=None):
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise ValueError(f"Choose an empty output, or resume a checkpoint from {directory}")
    settings = TrainingArguments(
        output_dir=str(directory), seed=args.seed, learning_rate=args.lr, weight_decay=.01,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accumulate, max_grad_norm=1., num_train_epochs=args.epochs,
        warmup_ratio=.1, lr_scheduler_type=args.schedule, optim=args.optimizer,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, prediction_loss_only=True,
        logging_steps=1, logging_nan_inf_filter=False, report_to=["tensorboard"], disable_tqdm=True,
        bf16=args.precision=="bf16", fp16=args.precision=="fp16",
        gradient_checkpointing=args.checkpointing, gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=torch.cuda.is_available(), ddp_find_unused_parameters=False,
        fsdp="full_shard auto_wrap" if args.sharding == "fsdp" else "",
        deepspeed=str(Path(__file__).with_name("zero3.json")) if args.sharding == "zero3" else None,
    )
    model.config.use_cache = False
    trainer = Trainer(model=model, args=settings, train_dataset=train_rows, eval_dataset=validation,
                      processing_class=tok, data_collator=partial(batch_examples, pad_token_id=tok.pad_token_id))
    result = trainer.train(resume_from_checkpoint=resume)
    if not math.isfinite(result.training_loss):
        raise FloatingPointError("Non-finite training loss")
    model.config.use_cache = True
    trainer.save_model(str(directory / "best"))
    trainer.save_state()
    return trainer


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(2)
    splits, texts = build_data(args.examples, args.documents, args.include_chat)
    if args.base:
        tok = AutoTokenizer.from_pretrained(args.base)
        options = {}
        if args.flash:
            options.update(attn_implementation="flash_attention_2",
                           dtype=torch.bfloat16 if args.precision == "bf16" else torch.float16)
        model = AutoModelForCausalLM.from_pretrained(args.base, **options)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
    else:
        train_texts = texts + [t for row in splits["train"] for t in
                               [row["response"], *(m["content"] for m in row["messages"])]]
        tok = tokenizer_for(train_texts, vocab_size=args.vocab)
        model = causal(args.family, len(tok), args.context, args.width, args.layers)
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError("SFT needs a tokenizer with a chat template and EOS")
    limit = min(model.config.max_position_embeddings, args.context)
    if args.mode in ("prompt", "prefix"):
        limit -= 8
    encoded = {k: [encode_chat(tok, row, limit) for row in v] for k, v in splits.items()}
    if not args.skip_pretrain:
        # Validation is on the downstream task, separate from the raw corpus.
        pre = train_stage(model, tok, chunks(tok, texts, limit), encoded["validation"],
                          args.output / "pretrain", args, resume=args.resume_pretrain)
        del pre
    model = adapt(model, args.mode)
    trainer = train_stage(model, tok, encoded["train"], encoded["validation"],
                          args.output / "sft", args, resume=args.resume)
    report = dict(settings={**vars(args), "family": model.config.model_type},
                  validation_loss=trainer.state.best_metric, best_step=trainer.state.best_global_step,
                  optimizer_steps=trainer.state.global_step,
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  total=sum(p.numel() for p in model.parameters()), documents=0 if args.skip_pretrain else len(texts),
                  splits={k:len(v) for k,v in splits.items()},
                  peak_cuda_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None)
    if args.test:
        loss, tokens = token_loss(trainer, encoded["test"])
        report.update(test_loss=loss, test_tokens=tokens, perplexity=math.exp(loss))
    if trainer.is_world_process_zero():
        splits.save_to_disk(str(args.output / "arrow"))
        (args.output / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--examples", type=Path, default=ROOT / "examples")
    cli.add_argument("--family", choices=FAMILIES, default="gpt2")
    cli.add_argument("--width", type=int, default=64, help="Hidden size for new models")
    cli.add_argument("--layers", type=int, default=2, help="Decoder blocks for new models")
    cli.add_argument("--vocab", type=int, default=768, help="Target byte BPE vocabulary size")
    cli.add_argument("--base", help="Local or Hugging Face causal model and tokenizer for continued training")
    cli.add_argument("--mode", choices=["full", "lora", "prefix", "prompt"], default="full")
    cli.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    cli.add_argument("--checkpointing", action="store_true")
    cli.add_argument("--flash", action="store_true", help="Use FlashAttention 2 with a compatible base")
    cli.add_argument("--sharding", choices=["none", "fsdp", "zero3"], default="none")
    cli.add_argument("--skip-pretrain", action="store_true")
    cli.add_argument("--include-chat", action="store_true", help="Include reviewed scratch_chat.jsonl in SFT")
    cli.add_argument("--resume-pretrain")
    cli.add_argument("--resume", help="Trusted local SFT checkpoint directory")
    cli.add_argument("--test", action="store_true", help="Evaluate held-out loss after checkpoint selection")
    cli.add_argument("--lr", type=float, default=.001)
    cli.add_argument("--optimizer", choices=["adamw_torch", "adafactor", "sgd", "rmsprop"], default="adamw_torch")
    cli.add_argument("--schedule", choices=["constant_with_warmup", "linear", "cosine"], default="cosine")
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--context", type=int, default=512)
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--accumulate", type=int, default=2)
    cli.add_argument("--documents", type=int, default=64)
    args = cli.parse_args()
    if args.width < 8 or args.width % 8 or args.layers < 1 or args.vocab < 265:
        cli.error("Use a positive width divisible by eight, at least one layer and vocabulary >= 265")
    if args.base and (args.width, args.layers, args.vocab) != (64, 2, 768):
        cli.error("A saved base supplies its own dimensions and tokenizer")
    if min(args.lr, args.epochs, args.batch, args.documents, args.accumulate) <= 0 or args.context < 32:
        cli.error("Use positive settings and context >= 32")
    if args.resume and not args.skip_pretrain:
        cli.error("Use --skip-pretrain and the original --base for an SFT resume")
    if args.mode != "full" and args.skip_pretrain and not args.base:
        cli.error("Adapter training needs a saved base model")
    if args.flash and (not args.base or args.precision == "fp32" or not torch.cuda.is_available()):
        cli.error("FlashAttention needs --base, CUDA, and --precision fp16 or bf16")
    if args.sharding != "none" and not args.skip_pretrain:
        cli.error("Launch one sharded SFT stage at a time with --skip-pretrain")
    run(args)


if __name__ == "__main__":
    main()
