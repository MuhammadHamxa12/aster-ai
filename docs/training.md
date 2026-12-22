# Model training and evaluation

[Aster AI](../README.md) / Training

The workspace can use a pretrained language model for chat and a separately trained encoder for document retrieval. The experiments below also include small language models trained from random weights. Run commands from the repository root.

## Model training

### Aster Scratch

[Scratch training](../ml/translation/train_scratch.py) initializes a 64-wide
[NumPy Transformer](../ml/translation/train_cpu_demo.py) from random weights.
It uses [UTF-8 byte tokens](../ml/translation/scratch_model.py), learned token
and position embeddings, masked self-attention, softmax, a ReLU feed-forward
layer, residual connections and an output projection. Manual backpropagation
and Adam update weights using next-token cross-entropy.

The recorded 86,917-parameter run used 384 public passages for pretraining.
Instruction tuning used 384 SQuAD questions, 300 release questions and
30 writing or chat examples repeated for balance, giving 1,044 training
rows. Only response targets contribute to instruction loss. Validation
selected pretraining epoch 3 and instruction epoch 1. The trainer saves
`weights.npz` and `report.json`. See [resume and compare](../ml/translation/README.md#train-and-compare-a-new-checkpoint)
for reviewed examples and larger context windows.

### Retrieval models and vector database

- [Encoder training](../ml/translation/train_encoder.py) uses 87,590 SQuAD
  questions and 18,896 passages. Queries and passages share a 32,768 × 96
  embedding table. Words and character four-grams map to buckets. Contrastive
  learning uses other passages in each batch as negatives. SparseAdam
  updates the 3,145,728 parameters. Validation MRR@5 selected epoch 2 of 3.
- [Index building](../ml/translation/vector_db.py) splits and deduplicates
  documents, stores embeddings with text and source URLs, then replaces the
  snapshot. SQLite FTS5 ranks keywords with BM25. sqlite-vec ranks vectors
  by cosine distance. Reciprocal rank fusion combines candidates before
  term, sentence and intent checks. The December 2026 build had 23,492 chunks.
- [The separate passage ranker](../ml/translation/train_ranker.py) uses six
  features and pairwise logistic loss. The [Stack Overflow collector](../ml/translation/collect_community.py)
  and [ranker comparison](../ml/translation/train_community.py) tested a candidate
  on 117 accepted answers. Validation kept the previous weights. The
  [release snapshot](../ml/translation/README.md#current-versions-and-2026-data)
  covers selected packages. Live retrieval does not retrain either model.

After installing the [lab dependencies](../ml/translation/lab/README.md#powershell-se-training)
and downloading both SQuAD files as shown in the [index guide](../ml/translation/RAG.md),
run these from the project root. Stop the server during replacement on Windows.

```powershell
$lab = '.\ml\translation\artifacts\lab-env\Scripts\python.exe'
$py = '.\.venv\Scripts\python.exe'
& $lab -m ml.translation.train_encoder
& $py -m ml.translation.vector_db
& $py -m ml.translation.evaluate_rag
& $py -m ml.translation.vector_db --query "What is botany?"
```

Without saved encoder weights the indexer uses an untrained projection.
Rebuild after changing weights or adding documents. The app can still
run without the vector database.

### PyTorch and Hugging Face lab

| Scope | Implemented and exercised |
| --- | --- |
| [Data preparation](../ml/translation/lab/prepare.py) | SQuAD and OPUS-100 samples, reviewed multilingual examples and translation pairs. [Corpus checks](../ml/translation/lab/corpus.py) cover duplicate templates, split leakage, padding and prompt masks. Tokenizer exercises cover byte BPE, WordPiece, Unigram and SentencePiece. |
| [Training](../ml/translation/lab/training.py) | Random initialization or an explicit base, full supervised fine-tuning, LoRA, prompt and prefix adapters, warmup, scheduling, clipping, gradient accumulation, TensorBoard, checkpoint selection and resume. |
| [Neural network exercises](../ml/translation/lab/basics.py) | Attention and gradient calculations, a small causal Transformer, learned and sinusoidal positions, memorization and unseen wording checks. |
| [Architectures](../ml/translation/lab/models.py) | Small GPT-2 and Qwen3 CPU runs. Short training exercises for BERT masked tokens, T5 span corruption and denoising, Llama, Falcon, Mistral and Mixtral. Includes MHA, MQA, GQA, RoPE, ALiBi, sliding windows, layer and RMS normalization, mixture of experts and distillation. |
| [Optimization](../ml/translation/lab/systems.py) | CPU checks for sparse attention, partitioned computations, weighted gradients, SGD, momentum, RMSprop, Adam, AdamW and Adafactor. |
| [Inference and evaluation](../ml/translation/lab/experiments.py) | KV cache, greedy, beam and sampled decoding, temperature, top-k, top-p, repetition penalty, exact match, BLEU, ROUGE-L and a pass@k utility. Intent metrics include precision, recall, F1 and accuracy. |
| [Optional FastAPI service](../ml/translation/lab/serve.py) | Token-protected local intent classification for pricing, support and unsubscribe. It has no account actions. |

The [multilingual recipe](../ml/translation/lab/README.md#bara-multilingual-training-run)
trained a 1,419,680-parameter GPT-2 from scratch with 160 pretraining
documents and 516 supervised rows. These included 236 passage questions,
250 translation pairs and 30 reviewed examples. The model used three
blocks, width 160, a 2,048-token vocabulary, 1,024 positions and 129 SFT
optimizer steps. [Local serving instructions](../ml/translation/lab/README.md#django-aur-fastapi-par-local-checks)
show how to test a saved checkpoint separately.

**GPU features awaiting validation** — CUDA, mixed precision,
[QLoRA with NF4](../ml/translation/train.py), gradient checkpointing on GPU,
FlashAttention 2, distributed FSDP, DeepSpeed ZeRO-3 and
[vLLM tensor, pipeline and expert parallelism](../ml/translation/lab/vllm_probe.py).
See [GPU experiments](../ml/translation/lab/README.md#gpu-par-optional-experiments).

## Human feedback and RLHF

**Reinforcement learning from human feedback (RLHF) remains future work.**
The workspace does not collect human rankings or learn automatically from
messages. A reviewed target answer for supervised training serves a
different purpose from a human comparison of two model replies.

- [Feedback exercises](../ml/translation/lab/feedback.py) use synthetic intent
  labels for one-token DPO, PPO with a learned reward and critic, GRPO with
  verifiable rewards, AI-judged preferences and a short TRL DPO run.
- [Full-response DPO](../ml/translation/lab/preferences.py) can train a LoRA
  adapter on [reviewed preference pairs](../ml/translation/lab/README.md#feedback-ke-saath-tuning).
  The recorded run paired reference replies with synthetic mismatches.
  No human-ranked model comparison dataset was used.
- A real feedback workflow still needs permission to use the data, privacy
  review, independent human comparisons, reviewer agreement checks and a
  held-out set. For reward-model-based RLHF, train and validate a reward model,
  optimize the chat policy and compare it with the supervised baseline before
  deployment. Keep a rollback checkpoint.

## What the tests measure

The [CPU results](../ml/translation/lab/RESULTS.md) describe the December 2026
runs. Retrieval, generation and software checks measure different things.

| Check | Observed result | Interpretation |
| --- | --- | --- |
| [Hybrid search](../ml/translation/evaluate_rag.py) | 83.99% Recall@1, 96.07% Recall@5 and 0.8895 MRR@5 on 1,655 questions over 387 held-out chunks | The expected passage appeared among the first five in 96.07% of cases. The full 23,492-chunk index and final responses were outside this benchmark. |
| Scratch decoder | 0/9 writing, 0/64 SQuAD and 0/87 release exact matches | The decoder alone performed poorly. Other answer routes can return sourced text. |
| Multilingual GPT-2 | 0/8 validation exact matches, test loss 6.046 on 152 answer tokens | The sample is small and exact match misses paraphrases. This checkpoint remains experimental. |
| Synthetic DPO | 17 training pairs, 5/8 validation preferences before and after | No measured gain. The adapter stays optional. |
| Software checks | Django application and training lab suites | These check behavior and numerical properties. They do not establish factual accuracy. |

Run the suites from the repository root. The second command requires
the separate lab environment.

```powershell
$env:ASTER_LIVE_SOURCES = '0'
.\.venv\Scripts\python.exe manage.py test --settings=config.settings.test
.\ml\translation\artifacts\lab-env\Scripts\python.exe -m unittest -v ml.translation.lab.checks
$env:ASTER_LIVE_SOURCES = '1'
```

## Remaining work

1. Improve answer quality with larger, licensed and reviewed multilingual
   instruction data, including multi-turn conversations. Evaluate
   unsupported questions, translation fidelity, factual errors and refusals.
2. Measure end-to-end accuracy, freshness, source relevance and latency on
   the full index. Include misses and provider outages. Expand the corpus
   and validate updates independently before replacing the live snapshot.
3. Build the human feedback and RLHF workflow above. No automatic retraining
   from conversations or automatic deployment of chat checkpoints is active.
4. Validate GPU training, memory limits, throughput and serving under load.
   Billion-parameter training has not been run. A shared deployment also needs
   access controls, rate limits, monitoring, backups and a tested rollback plan.
