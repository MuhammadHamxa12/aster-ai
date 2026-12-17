# Aster lab ke CPU results

## Multilingual training aur hybrid retrieval

16–17 December 2026 ke run mein SQuAD train ke 87,590 usable questions
aur 18,896 passages se 3,145,728 parameter encoder train hua. Teen epochs
mein validation MRR@5 par doosra epoch select hua. 1,455 validation
questions par dense recall@5 44.60% se 65.57% hua.

1,655 held-out questions par dense retrieval ne 350 passages mein se sahi
passage 46.95% dafa pehle aur 74.50% dafa top 5 mein dhoonda. Hybrid
evaluation mein unhi articles ke 387 chunks par recall@1 83.99% aur
recall@5 96.07% tha. Main snapshot ke 23,492 chunks par ye score measure
nahi hua. Yeh numbers final jawab ki accuracy nahi batate.

GPT-2 ka naya CPU run random weights se shuru hua. 1,419,680 parameters,
160 pretraining documents aur 516 supervised examples use hue. In mein
236 passage questions, OPUS-100 ke 69 English–Urdu, 89 English–French,
92 Arabic–English examples aur 30 reviewed examples shamil the.
Ek SFT epoch mein 129 optimizer steps hue. Validation loss 6.1452 aur
test ke 152 answer tokens par loss 6.0460 tha. Vocabulary change hui
is liye perplexity ka seedha muqabla purane model se nahi karna chahiye.
Validation exact match 0/8 tha. Synthetic DPO ke 17 pairs ke baad bhi
preferred answers 5/8 rahe. Validation loss 0.6931 se 0.6946 hua.
Naya decoder aur adapter default chat mein activate nahi kiye gaye.

## Initial training lab

16 December 2026 ko Windows par Python 3.13, PyTorch 2.9.1 CPU, Transformers
4.57.6, Datasets 4.8.5, PEFT 0.18.1 aur TRL 0.26.2 use hue. Training seed
7 tha. [Commands aur setup](README.md) repo root se chalte hain. Yeh chhote
models random weights se shuru hue. Kisi pretrained chat model se answers
generate nahi karwaye gaye.

## Kya seekha

- Softmax exercise mein numerical gradient −0.312411 tha. Ek SGD update se
  loss 0.169846 se 0.160340 hua.
- Ek sentence par TinyLM ki cross-entropy steps 0, 10 aur 100 par 1.95617,
  0.27583 aur 0.00211 thi. `Pakistan ka capital` par prediction `Islamabad` thi.
- Chaar countries ke training prompts par 4/4 sahi hue. `ki rajdhani` likhne
  par 2/4 sahi hue. France aur Kenya ke liye model ne `capital` aur `ka` kaha.
  Wording badalne se quality gir gayi.

## Chat training

64 documents ke pretraining corpus mein reviewed notes aur SQuAD ke training
articles se passages liye. Context 768 tokens, byte BPE vocabulary 768,
microbatch 2 aur accumulation 2 tha. SFT ne sirf response aur EOS par loss
lagaya. `--include-chat` se 13 reviewed examples add hue. Validation mein
8 aur held-out test mein 9 examples the.

| Run | Parameters | SFT examples | Epochs | Best step / total | Validation loss | Validation exact match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2 | 198,400 | 17 | 2 | 10 / 10 | 6.1206 | 0/8 |
| GPT-2 with chat | 198,400 | 30 | 18 | 144 / 144 | 4.5852 | 0/8 |
| Qwen3 with chat | 172,416 | 30 | 35 | 72 / 280 | 3.8028 | 0/8 |

GPT-2 ka pehla run 2 pretraining epochs aur learning rate 0.001 se hua.
Test ke 214 answer tokens par weighted cross-entropy 6.1890 aur perplexity
487.36 thi. Doosra run usi pretraining checkpoint se learning rate 0.002
par hua. Step 136 se resume kar ke step 144 ke saved weights ka SHA-256
uninterrupted run se match hua. Qwen3 ke liye 3 pretraining epochs ke baad
SFT learning rate 0.003 tha. Alag tokenizer aur training data ki wajah se
loss se akelay model quality decide nahi kar sakte.

Qwen3 ko Django chat API par paanch requests bhejeen. Sab HTTP 200 the.
`Kal shaam chai pe milte hain` ki English translation par model ka output
`Main.` tha. Exact match paraphrases ko bhi miss kar sakta hai, lekin is
example mein translation ghalat thi. Is wajah se workspace ka default
Aster Scratch aur existing retrieval hai. Lab checkpoint ko explicitly
select kar sakte hain. Live web lookup ki freshness in scores mein measure
nahi hui.

## Doosre experiments

- BERT, T5 aur chhe causal architectures par training update chalaya.
  Prompt tuning, prefix tuning, distillation aur teen decoding modes bhi chale.
  In checks se har architecture ki general chat quality measure nahi hui.
- 12 synthetic intent messages par LoRA fit kiya. Chhe alag examples par
  pehle GPT-2 ki accuracy 0/6 se 4/6 hui. Chat wale GPT-2 ki 2/6 se 2/6
  rahi. Itna chhota sample production quality ka estimate nahi deta.
- DPO, PPO, RLAIF aur GRPO single-token exercise chali. TRL DPOTrainer
  ke do steps chale. Reward labels synthetic the.
- CPU partitions ka maximum numerical error 4.77e-7 aur accumulated
  gradients ka 2.98e-8 tha. CUDA QLoRA, FlashAttention 2, distributed
  FSDP, ZeRO aur vLLM is machine par verify nahi hue.
- FastAPI ne missing token par 401 aur extra input field par 422 diya.
  Django ki owner-only order lookup aur shared retrieval ke tests bhi chale.
  86 Django tests aur 9 lab tests pass hue.
