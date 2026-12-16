"""Small, randomly initialized Transformers using a shared local vocabulary."""
import torch
from torch.nn import functional as F
from transformers import (
    BertConfig, BertForMaskedLM, FalconConfig, FalconForCausalLM, GPT2Config, GPT2LMHeadModel,
    LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, MixtralConfig, MixtralForCausalLM,
    Qwen3Config, Qwen3ForCausalLM, T5Config, T5ForConditionalGeneration,
)

FAMILIES = ("gpt2", "llama", "falcon", "mistral", "mixtral", "qwen3")


def causal(kind, size, context=512, width=64, layers=2):
    base = dict(vocab_size=size, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if kind == "gpt2":
        return GPT2LMHeadModel(GPT2Config(**base, n_embd=width, n_head=4, n_layer=layers, n_positions=context))
    common = dict(**base, hidden_size=width, intermediate_size=2*width, num_attention_heads=4,
                  num_hidden_layers=layers, max_position_embeddings=context)
    if kind == "falcon":
        return FalconForCausalLM(FalconConfig(**common, multi_query=True, alibi=True, ffn_hidden_size=2*width))
    common.update(num_key_value_heads=2, head_dim=width//4)
    if kind == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(**common))
    if kind == "llama":
        return LlamaForCausalLM(LlamaConfig(**common))
    if kind == "mistral":
        return MistralForCausalLM(MistralConfig(**common, sliding_window=16))
    if kind == "mixtral":
        return MixtralForCausalLM(MixtralConfig(**common, num_local_experts=4, num_experts_per_tok=2,
                                               output_router_logits=True))
    raise ValueError("Unknown model")


def step(model, **batch):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    out = model(**batch)
    out.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return out.loss.item()


def objectives(tok, texts, folder):
    ids = tok(texts[:2], padding=True, truncation=True, max_length=48, return_tensors="pt").input_ids
    keep = ids.ne(tok.pad_token_id)
    size = len(tok)
    if ids.shape[1] < 6:
        raise ValueError("At least six tokens required for denoising")
    results = {}
    bert = BertForMaskedLM(BertConfig(vocab_size=size, hidden_size=32, intermediate_size=64,
                                      num_hidden_layers=1, num_attention_heads=4, pad_token_id=0))
    masked = (torch.rand(ids.shape) < .15) & keep
    masked[:, 0] = True
    results["bert_mlm"] = step(bert, input_ids=ids.masked_fill(masked, tok.mask_token_id),
                               attention_mask=keep, labels=ids.masked_fill(~masked, -100))
    bert.save_pretrained(folder / "bert")
    t5 = T5ForConditionalGeneration(T5Config(vocab_size=size, d_model=32, d_ff=64, d_kv=8, num_heads=4,
                                              num_layers=1, decoder_start_token_id=0, pad_token_id=0, eos_token_id=2))
    sentinel = torch.full_like(ids[:, :1], tok.convert_tokens_to_ids("<extra_id_0>"))
    corrupted = torch.cat([ids[:, :1], sentinel, ids[:, 4:]], 1)
    target = torch.cat([sentinel, ids[:, 1:4], torch.full_like(sentinel, 2)], 1)
    results["t5_span"] = step(t5, input_ids=corrupted, attention_mask=corrupted.ne(0),
                              labels=target.masked_fill(target.eq(0), -100))
    results["t5_denoise"] = step(t5, input_ids=corrupted, attention_mask=corrupted.ne(0),
                                 labels=ids.masked_fill(~keep, -100))
    t5.save_pretrained(folder / "t5")
    for kind in FAMILIES:
        model = causal(kind, size, 64, 32, 1)
        results[kind] = step(model, input_ids=ids, attention_mask=keep, labels=ids.masked_fill(~keep, -100))
        model.save_pretrained(folder / kind)
    for name in ("bert", "t5", *FAMILIES):
        tok.save_pretrained(folder / name)
    return results


def distill(teacher, batch, temperature=2.):
    """One supervised student update with a frozen larger teacher."""
    teacher.eval()
    student = causal("gpt2", teacher.config.vocab_size, 512, 32, 1)
    x = batch["input_ids"][:, :128]
    mask = batch["attention_mask"][:, :128]
    with torch.no_grad():
        targets = (teacher(input_ids=x, attention_mask=mask).logits[:, :-1] / temperature).softmax(-1)
    optimizer = torch.optim.AdamW(student.parameters())
    pred = student(input_ids=x, attention_mask=mask).logits[:, :-1]
    valid = mask[:, 1:].bool()
    loss = F.kl_div((pred[valid]/temperature).log_softmax(-1), targets[valid],
                    reduction="batchmean") * temperature ** 2
    loss.backward()
    optimizer.step()
    return student, loss.item()


def decoding(model, tokenizer, text):
    model.eval()
    ids = tokenizer(text, return_tensors="pt")
    modes = dict(greedy=dict(do_sample=False),
                 sampling=dict(do_sample=True, top_k=10, top_p=.9, temperature=.8),
                 beam=dict(num_beams=3, do_sample=False))
    predictions = {}
    for name, kwargs in modes.items():
        result = model.generate(input_ids=ids.input_ids, attention_mask=ids.attention_mask,
                                max_new_tokens=12, use_cache=True, repetition_penalty=1.1, **kwargs)
        predictions[name] = tokenizer.decode(result[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
    return predictions
