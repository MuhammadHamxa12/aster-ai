# Aster AI

[Roman Urdu guide](Aster-AI-Guide.html) · Download or double-click the HTML file to explore how a question becomes an answer in Aster AI.

Aster AI is a Django chat workspace for questions, writing, translation and
project-based conversations. On Windows, `runworkspace` automatically uses
**Qwen3 4B Instruct** when the portable Ollama installation and its model
manifest are present. A clean checkout defaults to the experimental **Aster
Scratch** model. Both can use live public sources and a local search index.

[Run locally](#run-aster-ai) · [How answers work](#how-answers-work) ·
[Training guide](#model-training) · [Results](#what-the-tests-measure) ·
[RLHF status](#human-feedback-and-rlhf) · [Remaining work](#remaining-work)

## Run Aster AI

From the repository root in PowerShell, for an existing installation with
portable Qwen or a trained Scratch checkpoint, run the following command.

```powershell
.\.venv\Scripts\python.exe manage.py runworkspace
```

Open [Aster AI](http://127.0.0.1:8000/translate/). Stop with Ctrl+C. To use
a different port, append `127.0.0.1:8010` to the command. Restart after
changing settings or checkpoints. This command starts a development server.

For automatic selection leave `TRANSLATION_BACKEND` unset. The bundled
runtime uses `127.0.0.1:11435`, separate from desktop Ollama on port 11434.
An explicit backend selection takes precedence. Plain Django `runserver`
does not perform portable model discovery. See the [Ollama setup](ml/translation/README.md#windows-par-app-chalana)
for an installation without portable files.

### First checkout on Windows

Git excludes training data downloads, generated weights, vector databases,
local chat history and virtual environments. The default runtime needs its
own weights before startup. These commands create the environment, database
and a fresh CPU checkpoint. Use Python 3.13 for compatibility with the
separate training lab. The chat app needs neither Ollama nor an API key.

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py manage.py migrate
$artifacts = 'ml/translation/artifacts'
New-Item -ItemType Directory -Force -Path $artifacts | Out-Null
Invoke-WebRequest -UseBasicParsing -Uri 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json' -OutFile "$artifacts/squad-dev-v1.1.json"
$env:OPENBLAS_NUM_THREADS = '1'
$env:TRANSLATION_BACKEND = 'scratch'
& $py -m ml.translation.train_scratch
& $py manage.py runworkspace
```

This minimal run uses the dev corpus and local examples. The measured run
also included a dated release snapshot. See [Scratch training](ml/translation/README.md#train-aster-from-scratch)
for that option. Use a new output directory for later experiments.
For the trained search index, follow [vector database setup](ml/translation/RAG.md).

## How answers work

The [browser UI](apps/translation/templates/translation/workspace.html) and
[JavaScript client](static/js/translation.js) share the
[Django workspace](apps/translation/workspace.py). The historical route
`/translate/` serves the whole chatbot.

- Start a chat, search titles and messages with Ctrl+K or Command+K, pin,
  rename, archive, restore, delete or export a chat as Markdown. Create,
  rename or remove projects and move conversations between them. Deleting
  a project keeps its chats. Archived chats are read-only until restored.
- Django saves messages, sources, reply state and project membership. Anonymous
  history belongs to the browser session. Signed-in users have separate
  workspaces. History is paginated. New chats start with separate context.
- Copy formatted replies, retry a failed request or ask again. The server
  checks request IDs and limits concurrent generation per chat. The Ollama
  backend supports NDJSON streaming and stopping a partial reply. Scratch
  and Transformers return complete responses.
- The UI accepts up to 4,000 characters. The prompt builder considers up to
  three recent turns within a 4,000-character history budget. Models have
  smaller or different token limits. Scratch's 320-position checkpoint
  reserves 96 positions for generation, leaving at most 221 UTF-8 bytes
  for the current prepared text. Urdu may consume several bytes per character.
  Older turns and supporting excerpts only fit when space remains.

### Request routing

1. [Prompt handling](ml/translation/prompt.py) recognizes explicit translation
   requests, including supported Roman Urdu instructions. Other requests use
   the general writing prompt. Structured translation requests go to the model.
2. Chat checks [release notes](ml/translation/release_notes.py). Scratch and
   Transformers can serve reviewed lessons, roadmaps, definitions and
   [registry checks](ml/translation/freshness.py). The [Ollama conversation
   flow](ml/translation/conversation.py) also checks releases and registries.
3. For other eligible public questions, all three backends try
   [live lookup](ml/translation/live_sources.py) before the local vector index.
   Aster checks [publisher documentation](ml/translation/docs_search.py)
   alongside Wikimedia, MDN, Mwmbl or optional Brave, depending on the topic.
   It separates a concept from its context, checks spelling against evidence
   and can read an article body when a summary misses the answer.
   The chat displays **Checking sources…** during lookup. The **+ web**
   indicator shows that retrieval is enabled. Check each answer's links
   for the actual sources. Extracts may be in the publisher's language.
   Time-sensitive questions use dated results including Google News RSS
   or registry data. They skip the static vector index.
   Registry checks cache results for five minutes and can label a saved
   result verified within 24 hours. Related links alone do not verify a claim.
4. For stable questions without a web result, [local retrieval](ml/translation/rag.py)
   searches the public snapshot. The default response is a linked excerpt.
   With Transformers and `ASTER_RAG_GENERATE=1`, retrieved passages enter
   the generation prompt. A model error falls back to the excerpts.
5. Local Ollama can reformulate a missed public search once, using just
   the public topic terms. On ordinary questions it generates a reply from
   the retrieved evidence and recent turns, or from model knowledge if the
   lookup misses. A model-only answer has no source links. For detected
   time-sensitive facts Aster returns dated results or discloses a failed
   check. Related headlines alone may not establish an exact current value.
6. If earlier routes have no answer, [passage ranking](ml/translation/knowledge.py)
   can add a local reference before [model inference](ml/translation/runtime.py).
   Scratch can decline an incomplete or low-confidence reply. A source link
   identifies the evidence supplied. It cannot guarantee the answer is correct.

### Chat API

Use Django session cookies and CSRF protection for writes. The
[route definitions](apps/translation/urls.py) use the `/translate/` prefix.

| Route under `/translate/` | Purpose |
| --- | --- |
| `api/` | POST `{"message":"Explain supervised learning"}` with optional history, or structured translation fields. This endpoint does not create a saved chat. |
| `workspace/chats/` and `workspace/chats/<id>/` | Create, list, search, read, update and delete chats. |
| `workspace/chats/<id>/reply/`, `stop/` and `export/` | Send a message with a unique request ID, stop a reply or download Markdown. |
| `workspace/projects/` and `workspace/projects/<id>/` | List, create, rename and delete projects. |
| `workspace/orders/<id>/` | Read the signed-in owner's item count and promised delivery date. Refund status is unknown. This separate database read does not send orders to the model. |

### Configuration and data boundaries

Set process environment variables before startup. [.env.example](.env.example)
lists the names. Keep tokens and local databases out of Git.

| Setting | Behavior |
| --- | --- |
| `TRANSLATION_BACKEND` | Choose `scratch`, `transformers` or `ollama`. Leave unset for portable Qwen discovery in `runworkspace` on Windows, otherwise Scratch. |
| `ASTER_MODEL_CHECKPOINT` | Scratch weights, normally `ml/translation/artifacts/aster-scratch/weights.npz`. |
| `ASTER_VECTOR_SEARCH`, `ASTER_VECTOR_DB` | Local search defaults on if the snapshot exists. The default path ends in `knowledge/passages.sqlite3`. |
| `ASTER_RAG_GENERATE` | Defaults off. Only affects the Transformers local vector answer path. |
| `ASTER_LIVE_SOURCES`, `ASTER_GENERAL_WEB` | Set the first to 0 to disable general web and release-note searches. Set the second to 0 to disable Mwmbl, publisher index discovery and deeper article search. Registry checks are independent. |
| `ASTER_BRAVE_API_KEY`, `ASTER_MWMBL_API_KEY` | Optional server-side search credentials. |
| `TRANSLATION_HF_MODEL`, `TRANSLATION_ADAPTER`, `TRANSLATION_LOAD_IN_4BIT` | Set an explicit local model path for your own checkpoint. Otherwise Transformers defaults to the pretrained Qwen3-4B identifier. The optional adapter must match its base. Four-bit loading needs CUDA. |
| `TRANSLATION_OLLAMA_MODEL`, `TRANSLATION_OLLAMA_URL`, `TRANSLATION_TIMEOUT` | [Optional Ollama setup](ml/translation/README.md#windows-par-app-chalana). A remote URL sends prompts and context to that server. |

Live lookup can send extracted terms to third parties. Avoid including
private material in search questions. Local model selection alone does
not guarantee offline operation. The vector snapshot is shared across
users. Only import reviewed public documents. Chat history stays separate
from the index and does not automatically update model weights.

## Model training

### Aster Scratch

[Scratch training](ml/translation/train_scratch.py) initializes a 64-wide
[NumPy Transformer](ml/translation/train_cpu_demo.py) from random weights.
It uses [UTF-8 byte tokens](ml/translation/scratch_model.py), learned token
and position embeddings, masked self-attention, softmax, a ReLU feed-forward
layer, residual connections and an output projection. Manual backpropagation
and Adam update weights using next-token cross-entropy.

The recorded 86,917-parameter run used 384 public passages for pretraining.
Instruction tuning used 384 SQuAD questions, 300 release questions and
30 writing or chat examples repeated for balance, giving 1,044 training
rows. Only response targets contribute to instruction loss. Validation
selected pretraining epoch 3 and instruction epoch 1. The trainer saves
`weights.npz` and `report.json`. See [resume and compare](ml/translation/README.md#train-and-compare-a-new-checkpoint)
for reviewed examples and larger context windows.

### Retrieval models and vector database

- [Encoder training](ml/translation/train_encoder.py) uses 87,590 usable
  questions and 18,896 passages. Queries and passages share a 32,768 × 96
  embedding table. Words and character four-grams map to buckets. Contrastive
  learning uses other passages in each batch as negatives. SparseAdam
  updates the 3,145,728 parameters. Validation MRR@5 selected epoch 2 of 3.
- [Index building](ml/translation/vector_db.py) splits and deduplicates
  documents, stores embeddings with text and source URLs, then replaces the
  snapshot. SQLite FTS5 ranks keywords with BM25. sqlite-vec ranks vectors
  by cosine distance. Reciprocal rank fusion combines candidates before
  term, sentence and intent checks. The December build had 23,492 chunks.
- [The separate passage ranker](ml/translation/train_ranker.py) uses six
  features and pairwise logistic loss. The [Stack Overflow collector](ml/translation/collect_community.py)
  and [ranker comparison](ml/translation/train_community.py) tested a candidate
  on 117 accepted answers. Validation kept the previous weights. The
  [release snapshot](ml/translation/README.md#current-versions-and-2026-data)
  covers selected packages. Live retrieval does not retrain either model.

After installing the [lab dependencies](ml/translation/lab/README.md#powershell-se-training)
and downloading both SQuAD files as shown in the [index guide](ml/translation/RAG.md),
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
| [Data preparation](ml/translation/lab/prepare.py) | SQuAD and OPUS-100 samples, reviewed English, Urdu and Roman Urdu examples, Arabic and French pairs. [Corpus checks](ml/translation/lab/corpus.py) cover duplicate templates, split leakage, padding and prompt masks. Tokenizer exercises cover byte BPE, WordPiece, Unigram and SentencePiece. |
| [Training](ml/translation/lab/training.py) | Random initialization or an explicit base, full supervised fine-tuning, LoRA, prompt and prefix adapters, warmup, scheduling, clipping, gradient accumulation, TensorBoard, checkpoint selection and resume. |
| [Neural network exercises](ml/translation/lab/basics.py) | Attention and gradient calculations, a small causal Transformer, learned and sinusoidal positions, memorization and unseen wording checks. |
| [Architectures](ml/translation/lab/models.py) | Small GPT-2 and Qwen3 CPU runs. Short training exercises for BERT masked tokens, T5 span corruption and denoising, Llama, Falcon, Mistral and Mixtral. Includes MHA, MQA, GQA, RoPE, ALiBi, sliding windows, layer and RMS normalization, mixture of experts and distillation. |
| [Optimization](ml/translation/lab/systems.py) | CPU checks for sparse attention, partitioned computations, weighted gradients, SGD, momentum, RMSprop, Adam, AdamW and Adafactor. |
| [Inference and evaluation](ml/translation/lab/experiments.py) | KV cache, greedy, beam and sampled decoding, temperature, top-k, top-p, repetition penalty, exact match, BLEU, ROUGE-L and a pass@k utility. Intent metrics include precision, recall, F1 and accuracy. |
| [Optional FastAPI service](ml/translation/lab/serve.py) | Token-protected local intent classification for pricing, support and unsubscribe. It has no account actions. |

The [multilingual recipe](ml/translation/lab/README.md#bara-multilingual-training-run)
trained a 1,419,680-parameter GPT-2 from scratch with 160 pretraining
documents and 516 supervised rows. These included 236 passage questions,
250 translation pairs and 30 reviewed examples. The model used three
blocks, width 160, a 2,048-token vocabulary, 1,024 positions and 129 SFT
optimizer steps. [Local serving instructions](ml/translation/lab/README.md#django-aur-fastapi-par-local-checks)
show how to test a saved checkpoint separately.

**Configured but unverified on this CPU machine** — CUDA, mixed precision,
[QLoRA with NF4](ml/translation/train.py), gradient checkpointing on GPU,
FlashAttention 2, distributed FSDP, DeepSpeed ZeRO-3 and
[vLLM tensor, pipeline and expert parallelism](ml/translation/lab/vllm_probe.py).
See [GPU experiments](ml/translation/lab/README.md#gpu-par-optional-experiments).

## Human feedback and RLHF

**Real human-feedback reinforcement learning (RLHF) remains pending.**
The workspace does not collect human rankings or learn automatically from
messages. A reviewed target answer for supervised training serves a
different purpose from a human comparison of two model replies.

- [Feedback exercises](ml/translation/lab/feedback.py) use synthetic intent
  labels for one-token DPO, PPO with a learned reward and critic, GRPO with
  verifiable rewards, AI-judged preferences and a short TRL DPO run.
- [Full-response DPO](ml/translation/lab/preferences.py) can train a LoRA
  adapter on [reviewed preference pairs](ml/translation/lab/README.md#feedback-ke-saath-tuning).
  The recorded run paired reference replies with synthetic mismatches.
  No human-ranked model comparison dataset was used.
- A real feedback workflow still needs permission to use the data, privacy
  review, independent human comparisons, reviewer agreement checks and a
  held-out set. For reward-model-based RLHF, train and validate a reward model,
  optimize the chat policy and compare it with the supervised baseline before
  deployment. Keep a rollback checkpoint.

## What the tests measure

The [CPU results](ml/translation/lab/RESULTS.md) describe the December 2026
runs. Retrieval, generation and software checks measure different things.

| Check | Observed result | Interpretation |
| --- | --- | --- |
| [Hybrid search](ml/translation/evaluate_rag.py) | 83.99% recall@1 and 96.07% recall@5 on 1,655 questions over 387 held-out chunks | The expected passage appeared among the first five in 96.07% of cases. The full 23,492-chunk index and final responses were outside this benchmark. |
| Scratch decoder | 0/9 writing, 0/64 SQuAD and 0/87 release exact matches | The decoder alone performed poorly. Other answer routes can return sourced text. |
| Multilingual GPT-2 | 0/8 validation exact matches, test loss 6.046 on 152 answer tokens | The sample is small and exact match misses paraphrases. This checkpoint remains experimental. |
| Synthetic DPO | 17 training pairs, 5/8 validation preferences before and after | No measured gain. The adapter stays optional. |
| Software checks | 93 Django and 12 lab tests passed | These check behavior and numerical properties. They do not establish factual accuracy. |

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
   instruction data, especially Roman Urdu and multi-turn examples. Evaluate
   unsupported questions, translation fidelity, factual errors and refusals.
2. Measure end-to-end accuracy, freshness, source relevance and latency on
   the full index. Include misses and provider outages. Expand the corpus
   and validate updates independently before replacing the live snapshot.
3. Build the human feedback and RLHF workflow above. No automatic retraining
   from conversations or automatic deployment of chat checkpoints is active.
4. Validate GPU training, memory limits, throughput and serving under load.
   Billion-parameter training has not been run. A shared deployment also needs
   access controls, rate limits, monitoring, backups and a tested rollback plan.

The independent [delivery-risk service](#delivery-risk-data-preparation) uses
its own model and datasets. It does not generate chat replies. See the
[contribution workflow](CONTRIBUTING.md) for branches and pull requests.

## Directory structure

```text
python-course/
|-- apps/
|   |-- core/
|   |   |-- apps.py
|   |   |-- http/
|   |   |-- models/
|   |   |-- forms/
|   |   |-- selectors/
|   |   |-- services/
|   |   |-- notifications/
|   |   |-- tasks/
|   |   |-- management/commands/
|   |   |-- migrations/
|   |   |-- templates/core/
|   |   `-- tests/
|   |-- translation/
|   |   |-- management/commands/
|   |   |-- migrations/
|   |   |-- templates/translation/
|   |   |-- models.py
|   |   |-- views.py
|   |   `-- workspace.py
|   `-- orders/
|       |-- http/
|       |-- integrations/
|       |-- models/
|       |-- migrations/
|       `-- tests/
|-- inference/
|-- ml/
|   |-- translation/
|   |   |-- examples/
|   |   |-- lab/
|   |   |-- RAG.md
|   |   `-- README.md
|   `-- delivery_risk/
|-- config/
|   |-- settings/
|   |   |-- base.py
|   |   |-- local.py
|   |   |-- production.py
|   |   `-- test.py
|   |-- asgi.py
|   |-- wsgi.py
|   `-- urls.py
|-- static/
|   |-- css/
|   |-- images/
|   `-- js/
|-- templates/base.html
|-- .env.example
|-- manage.py
`-- requirements.txt
```

`config/` owns project settings, entry points, and the root URL configuration. `apps/core/` reserves space for shared infrastructure and illustrates the package layout for future domain apps.

| Package | Responsibility |
| --- | --- |
| `http/` | Django views, request parsing, and response handling |
| `forms/` | Form validation and submitted input |
| `models/` | Django ORM models and schema definitions |
| `selectors/` | Reusable database reads |
| `services/` | Application operations and transactions |
| `notifications/` | Notification content and delivery adapters |
| `tasks/` | Background entry points that call application services |
| `management/commands/` | Django management command entry points |
| `migrations/` | Database schema history |
| `templates/<app_label>/` | App-specific HTML templates |
| `tests/` | Tests for the app's interfaces and behavior |

When adding a domain app, put it under `apps/`, register its app config, and include its URL configuration from `config/urls.py`. Create modules when the app needs their corresponding responsibilities. If you split models across files, import concrete model classes from that app's `models/__init__.py` so Django discovers them.

## Local setup on Windows

Follow [Run Aster AI](#run-aster-ai) for the workspace. For the administration
and order APIs alone, install the root requirements and run migrations as
above. Use `.\.venv\Scripts\python.exe manage.py createsuperuser`, then
`.\.venv\Scripts\python.exe manage.py runserver` for [Django Admin](http://127.0.0.1:8000/admin/).
The [workspace guide](ml/translation/README.md) covers additional CPU
experiments, software release data and optional Ollama and CUDA workflows.

## Delivery risk data preparation

Place `olist_orders_dataset.csv` and `olist_order_items_dataset.csv` in `ml/data/raw/`. Both files are available from the [Olist datasets repository](https://github.com/olist/work-at-olist-data/tree/master/datasets). The [dataset card](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) describes the original dataset and its license.

```powershell
.\.venv\Scripts\python.exe -m ml.delivery_risk
.\.venv\Scripts\python.exe -m unittest discover -s ml/tests
```

The preparation command writes one row per usable delivered order to `ml/data/processed/delivery_risk.csv` and prints a JSON report with row counts, exclusions, and the late-order rate. An order is late when the actual delivery calendar date falls after the promised date. The output includes item count, item and freight totals, purchase weekday, and promised lead time. The raw and generated data folders are ignored by Git.

### Train and evaluate the delivery-risk model

```powershell
.\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.\.venv\Scripts\python.exe -m ml.delivery_risk
.\.venv\Scripts\python.exe -m ml.delivery_risk.train
```

Training uses older orders, chooses a classification threshold on a later validation period, and compares the final model with a majority-class baseline on the newest test period. Dates stay in a single partition. Training and validation use only labels that were available before the next period began. The actual delivery date is retained as `label_available_date` for that check. Prediction inputs contain only purchase weekday, promised lead time, item count, and price and freight totals. The model estimates risk among orders that were eventually delivered.

Each run writes `model.pkl` and `metrics.json` under a new versioned folder in `ml/data/models/`. The report records the data checksum, runtime versions, threshold, split sizes, and test metrics. Load model files you trained and trust with the recorded runtime versions.

### Analyze model errors

```powershell
.\.venv\Scripts\python.exe -m pip install -r ml/requirements-analysis.txt
.\.venv\Scripts\python.exe -m ml.delivery_risk.analyze ml/data/models/<run-folder>
```

Use the same prepared CSV that the training run used. The analysis writes a precision–recall curve, a confusion matrix at the saved cutoff, and a CSV of errors grouped by the promised delivery window to the run's `analysis/` folder. `numpy_prediction.csv` shows the standardized inputs, model weights, and their products for one held-out order. Add those products and the intercept to get the logit. Applying the sigmoid gives the same risk score as the saved pipeline.

`threshold_comparison.csv` compares the saved F1 cutoff with cutoffs chosen to flag at most 5%, 10%, or 20% of validation orders. Each fixed cutoff is evaluated on the held-out orders. Compare false alerts, late orders missed, and alert rates. Test alert rates can differ from validation budgets.

### Train an offline candidate

```powershell
.\.venv\Scripts\python.exe -m ml.delivery_risk.candidate ml/data/models/<run-folder> --output ml/data/experiments/delivery-risk-hist-gradient-boosting-v1
```

The gradient-boosted candidate adds distinct seller count, maximum item price, and maximum item freight to the original input fields. Use the same prepared CSV and raw items as the baseline experiment. Both models are compared on the same time split. The candidate cutoff and alert budgets are selected on validation data. The report reuses the historical test period, so use a fresh period for a release decision. The candidate requires three extra inputs and is stored separately from the artifact used by FastAPI.

For the shipping-route experiment, add `olist_customers_dataset.csv` and `olist_sellers_dataset.csv` from the [Olist datasets repository](https://github.com/olist/work-at-olist-data/tree/master/datasets) to `ml/data/raw/`.

```powershell
.\.venv\Scripts\python.exe -m ml.delivery_risk.candidate ml/data/models/<run-folder> --route-data-dir ml/data/raw --output ml/data/experiments/delivery-risk-shipping-routes-v2
```

The route features count seller states and measure the fraction of line items shipped from another state, the same city and state, or the same postal prefix. They describe the route using purchase-time location metadata.

### Run the FastAPI inference service

From the project root, install the inference dependencies and set the path to a trusted `model.pkl` from the training step. Replace `<run-folder>` with the folder printed by the training command.

```powershell
.\.venv\Scripts\python.exe -m pip install -r inference/requirements.txt
$env:DELIVERY_RISK_MODEL_PATH = 'ml\data\models\<run-folder>\model.pkl'
.\.venv\Scripts\python.exe -m uvicorn inference.main:app --port 8001
```

Open [API documentation](http://127.0.0.1:8001/docs). `GET /health` checks that the service is running. `GET /ready` checks that a model is loaded. `POST /v1/predict` accepts `purchase_weekday` (Monday is 0), `promised_lead_days`, `item_count`, `items_total_brl`, and `freight_total_brl`. The response gives the model version and its risk score from 0 to 1. The service stays on localhost for local development and returns scores for evaluation without triggering alerts.

Run `.\.venv\Scripts\python.exe -m unittest discover -s inference/tests` for the API tests.

### Use the Django orders API

Run Django on port 8000 and the FastAPI inference service on port 8001. Django uses `DELIVERY_RISK_API_URL` as its internal inference service URL. Order endpoints use Django session authentication and CSRF protection. For local API testing with a browser, sign in through Django Admin and send the session cookie plus the CSRF token with POST requests.

| Method and route | Result |
| --- | --- |
| `POST /api/v1/orders/` | Save an order and record the first prediction attempt. |
| `GET /api/v1/orders/` | List the signed-in user's orders, optionally with `?page=2`. |
| `GET /api/v1/orders/<order_uuid>/` | Read one order and its prediction attempts. |
| `POST /api/v1/orders/<order_uuid>/predictions/` | Run inference again and append the new result. |

For order creation, send the following JSON fields. Prices and freight costs are in Brazilian reais to match the training data.

```json
{
  "purchase_date": "2018-08-08",
  "promised_delivery_date": "2018-08-18",
  "item_count": 2,
  "items_total_brl": "100.00",
  "freight_total_brl": "15.00"
}
```

Send a UUID in the optional `Idempotency-Key` header to safely retry the same order creation. A repeated request with the same inputs returns the existing order. Reusing the key with different inputs returns HTTP 409. If inference fails, Django preserves the order and records an `unavailable` attempt so the client can retry separately.

## Deployment settings

Set `DJANGO_SETTINGS_MODULE=config.settings.production`, a unique `DJANGO_SECRET_KEY`, and comma-separated `DJANGO_ALLOWED_HOSTS`. Use the SMTP settings in `.env.example` when email delivery is needed. Run migrations and `collectstatic` using the deployment settings, then configure the hosting environment to serve the collected files at `/static/`. The current database configuration uses SQLite and requires a persistent writable volume if deployed with those defaults.
