# Aster AI Workspace

The workspace stores chats in Django. New Chat starts a separate draft and
reloading a saved chat restores its messages. The Aster Scratch model
is a small CPU experiment with a 320-token context and limited answer quality.
It includes recent turns and source text when they fit its context window.
See the [runtime overview](../../README.md#how-answers-work), [CPU results](lab/RESULTS.md)
and [RLHF status](../../README.md#human-feedback-and-rlhf).

## Train Aster from scratch

For the PyTorch training exercises, Hugging Face model families, tokenizers,
adapters, preference training and serving, see the [training lab](lab/README.md).
The following instructions cover the original NumPy runtime.

Aster Scratch starts with random weights and learns token embeddings, causal
self-attention, a feed-forward layer, residual connections, and an output
projection. It encodes text as UTF-8 bytes and uses next-token cross-entropy,
manual backpropagation, and Adam. Pretraining uses Wikipedia passages from
[SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) (CC BY-SA 4.0).
Supervised instruction training uses human-written SQuAD questions, the repo's
reviewed writing examples, and optionally a local snapshot of official software
releases. The trainer masks prompt tokens and scores the response and end token. Article and
release categories are split before sampling. The trainer selects each phase's
checkpoint on its validation split and evaluates the final model on held-out prompts.

From the repository root in PowerShell, after installing `requirements.txt`
and running `manage.py migrate`:

```powershell
New-Item -ItemType Directory -Path ml/translation/artifacts -Force
Invoke-WebRequest -Uri 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json' -OutFile ml/translation/artifacts/squad-dev-v1.1.json
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m ml.translation.train_scratch
.\.venv\Scripts\python.exe manage.py runworkspace
```

Skip the download if the SQuAD file already exists. To include the verified
release dataset, pass `--releases ml/translation/artifacts/releases/history.json`
to the trainer if that snapshot is present. By default, training writes
`weights.npz` and `report.json` under `ml/translation/artifacts/aster-scratch/`.
For another run, use `--output` with a new directory and set
`ASTER_MODEL_CHECKPOINT` to its `weights.npz` file before starting the workspace.
Reports include source checksums, split sizes, losses, and held-out exact matches.
Ollama, pretrained weights, and accounts are optional for the workspace and play
no role in training or serving Aster Scratch.

Open `http://127.0.0.1:8000/translate/`. Treat responses as experimental.
The model can produce incorrect or fragmentary answers, especially on unseen
or multilingual prompts. Generation rejects incomplete, repetitive, or
low-confidence output. The confidence check does not validate facts.
Current release questions can still use the existing
source lookup when a verified source is available. A release snapshot covers a
subset of software records and does not constitute comprehensive 2026 knowledge.
For supported definition questions, Scratch can return a reviewed English or
Roman Urdu explanation with its source. The local topic matcher tolerates a
small typo in the subject. Definitions use the reference notes directly.
Scratch also serves a reviewed deep learning roadmap in English or Roman Urdu,
with links to the relevant learning resources. Roadmap sections come from local
study notes and can cover a short follow-up after a deep learning question.
Requests for foundations examples and formulas can show individual reviewed
topics or expand the foundations section of the roadmap.

### Live public sources

Scratch and Transformers try live lookup before consulting the local
[vector and keyword index](RAG.md) for unanswered stable topics. The default
response shows linked excerpts. A Transformers checkpoint can use these
passages for generation with `ASTER_RAG_GENERATE=1`.

For eligible factual questions, the local RAG pipeline removes query filler,
separates the topic from the question intent, and retrieves candidate passages.
It uses Wikimedia for general subjects, MDN for web-development questions, and
the local passage index as an offline source when a live lookup misses. Latest
software releases use official registries. Recent news shows relevant headlines
with publication dates from Google News RSS.

[Documentation search](docs_search.py) uses publisher indexes for Laravel,
Django, FastAPI, Flask, Python, React, Next.js, Vue, Node.js, PostgreSQL,
NumPy and PyTorch. It discovers pages at request time, reads up to four
candidates concurrently and prefers a matching paragraph. It can follow a
section of a split manual. One same-host redirect is allowed after checking
robots rules and public HTTPS addresses. Eligible pages are cached in
15-minute windows. Documentation searches can miss a topic if the index
changes or the publisher is slow. The app also checks other sources.

For scoped questions like “what is X in Y?”, the app can check X separately
and restore Y in the corrected search. When an introduction misses a fact,
the app can examine the matching article body within a 256 KB limit.
General concept answers are labeled when the narrower context is unverified.
Undated concept fallbacks are disabled for current questions. These changes
affect retrieval and leave training weights unchanged.

If the first search misses, Aster checks spelling suggestions returned by the
search index. It can also recognize an adjacent letter swap from the previous
public topic or a matching result title. A retry can change up to two words
by one edit each. Dates, versions, short acronyms and the requested intent
stay intact. Aster runs at most one corrected search and shows the spelling
when it returns a sourced answer. For recent questions, a spelling suggestion
can guide the search but cannot supply evidence of a current event.

Short follow-ups such as `types batao` and `latest news` reuse the preceding
public topic within the same chat. When article HTML exceeds the download
limit, Aster can use a compact outline to find categories. These steps improve
retrieval without changing the Transformer weights. Coverage depends on the
available sources, their response times and how clearly the question identifies
the subject.

Questions about release features and changes read official release notes for
the requested version. Laravel, Django and Python have versioned documentation
providers. Other known projects and explicitly named public GitHub repositories
can use the exact release tag. Stable-version lookups and changelog requests use
separate paths. A partial web match can show related source links without
claiming the pages verify a direct answer.

For broader web coverage, configure `ASTER_BRAVE_API_KEY` as a server-side
environment variable. The optional Brave LLM Context provider returns passages
from a general web index and uses a freshness filter for current questions.
The default workspace also searches the [public Mwmbl web index](https://developer.mwmbl.org/)
without credentials. Set `ASTER_GENERAL_WEB=0` to disable Mwmbl, documentation
index discovery and deeper article search, or use an optional
`ASTER_MWMBL_API_KEY` for identified access. Anonymous access has an IP-based
request quota, and the workspace limits uncached anonymous lookups to about one
per second. When several providers are eligible, requests share a bounded
lookup window and cached responses. The app ranks passage matches and composes
a cited extractive answer. Explicit year questions can retrieve dated reporting
from that year. Undated results can surface as related links and do not establish
that an answer is current.

When a question asks for options, detail, or has weak search snippets, the
workspace can read a small number of relevant source pages and rank their
sections. Lists can come from a source's examples or comparison table. Public
HTML reads are bounded, respect robots.txt, and connect only to public HTTPS
addresses. Current answers from read pages require an appropriate date in the
publisher metadata. If a page is blocked or unavailable, search excerpts and
other eligible sources can still contribute.
Reviewed explanations are available for selected topics. General source extracts
can be in English when the question is in Roman Urdu. Wikipedia extracts link
to the article and follow [Wikipedia's text licensing terms](https://en.wikipedia.org/wiki/Wikipedia:Copyrights).

Set `ASTER_LIVE_SOURCES=0` to disable general web and release-note lookups.
Package registry checks run independently. General searches send extracted
topic terms. A remote model can receive conversation context.
If Scratch abstains or cannot fit a prompt
and there is no source answer, the workspace asks for clarification in the chat.

The CPU reference run trained 86,917 parameters. Its pretraining validation
loss moved from 5.5635 to 2.5392. The final checkpoint produced zero exact
matches on 9 held-out writing prompts, 64 SQuAD questions, and 87 release
questions. This run verifies the end-to-end training and serving path.

### Train and compare a new checkpoint

Use `--reviewed` with JSONL containing reviewed `message` and `response` fields,
and optional `history`. The trainer reads the files you pass. It rejects
duplicate prompts and leaves the active checkpoint alone. Add `--from-checkpoint`
to resume our own weights. `--context 1024` adds randomly initialized positional
weights for the extended context and trains them with the rest of the model.
Save each candidate to a new directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m ml.translation.train_scratch `
  --from-checkpoint ml/translation/artifacts/aster-scratch/weights.npz `
  --context 1024 `
  --reviewed ml/translation/examples/reviewed_foundations.jsonl `
  --output ml/translation/artifacts/aster-scratch-context-1024
```

Each candidate report compares the same held-out questions against the parent.
Review exact matches, unanswered questions, and nonmatching answers before
changing `ASTER_MODEL_CHECKPOINT`. An unchanged score or an increase in
nonmatching answers can leave the current model active. Saved conversations
stay in the chat database until you explicitly provide reviewed training examples.

## Workspace and chat history

- Create projects from the sidebar, open a project to start chats inside it,
  or move a conversation using its action menu.
- Pin, rename, archive, restore, export, and delete chats from the action menu.
  Search uses titles and saved messages. Ctrl+K or Command+K opens search.
- Local Ollama replies stream into the message window. Use the square Stop
  button to interrupt an active reply. Available partial text stays in the chat.
  Completed replies show formatted headings, lists, and code blocks.
- Archived conversations are read-only until restored. Deleting a project
  keeps its conversations and removes their project assignment.
- Anonymous history belongs to the Django session in that browser.
  Authenticated users have separate workspaces associated with their accounts.
  Conversations from the earlier transient UI were never saved to the database.

Run `manage.py migrate` to create the workspace tables. The chat list and
transcript use cursor pagination. Indexes scope lookups by workspace and
project, and one reply per chat can be in progress at a time. The default
development SQLite database and local model run on one machine. For a shared
deployment, configure a production database and a separately hosted model
runtime. The existing `TRANSLATION_OLLAMA_URL` selects the inference server.

## Real-data source ranking

Aster AI can supply a public reference passage to the selected model.
This fallback uses a local snapshot and a separate lexical ranker. The
chat shows a source link when a passage is supplied.

The trained ranker uses six retrieval features and pairwise logistic loss to
learn which passages answer real, human-written SQuAD questions. Articles were
split into 33 training, 7 validation, and 8 test groups before creating training
pairs. The saved run included 7,460 SQuAD training questions and 300
release questions with 84,410 positive–negative comparisons in total.
On 1,655 held-out SQuAD questions, top-1 passage accuracy increased
from 85.44% to 87.79% and MRR@12 from 0.9014 to 0.9163.
These metrics score retrieval of the answer-bearing passage. The optional Qwen
generator uses its pretrained checkpoint unless you supply a custom adapter
from the separate CUDA workflow below.
[SQuAD dataset and license](https://rajpurkar.github.io/SQuAD-explorer/)

From PowerShell in the project root, train the ranker as follows. It includes
release history when a snapshot is present. Scores can change with the snapshot.

```powershell
curl.exe -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o ml/translation/artifacts/squad-dev-v1.1.json
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m ml.translation.train_ranker
```

The run saves the learned weights and metrics under `ml/translation/artifacts/knowledge`.
Restart Django to load updated weights. Deployment can point to copied artifacts
through `TARJUMA_KNOWLEDGE_CORPUS` and `TARJUMA_KNOWLEDGE_RANKER`. A small set
of sourced notes ships with the project for introductory ML questions.
SQuAD passages come from Wikipedia under CC BY-SA 4.0 and retain article links.

## Current versions and 2026 data

For supported software, a question such as “Laravel ka current version knsa
chal rha ha?” queries the official package registry directly. Aster AI shows
the stable version, release date when supplied, and lookup time in Pakistan
Standard Time. Laravel uses Packagist and PHP uses PHP.net. PyTorch (torch),
NumPy, TensorFlow, pandas and scikit-learn use PyPI. A combined version
question verifies both products, and a short follow-up such as “or php ka”
can use the version question from the same chat. Registry requests use predefined package
identifiers. Only the identifier goes to the registry. The user's chat is
processed locally.

The router tolerates common spelling mistakes in release keywords, including
“lastest relase” and “versoin”, and recognizes short questions like “Django
latest”. It keeps the original chat text intact. For products outside the
registry list, public web search uses the corrected keywords when enabled.

The live result is briefly cached for five minutes. If the registry is
unreachable, a snapshot checked in the past 24 hours can be shown with its
original verification time and a last-verified label. Aster AI says when a live
claim cannot be verified. Current-version queries skip the static passage
ranker. For an older saved version reply, **Check latest** creates a fresh
check in the same conversation and keeps the original message in history.

Aster AI collected 130 official stable release records published in 2026 on
11 December 2026. The reference ranker was refreshed with these records and
SQuAD. Release-date questions are derived from the official metadata, and the
release data is split by project for training and evaluation. Historical
release passages can support questions about a specified version.

> The default runtime uses Aster Scratch. Qwen3-4B-Instruct-2507 is an
> optional pretrained checkpoint. The lab also trains a much smaller Qwen3
> architecture from random weights. Live registry checks do not change
> the weights of any of these models.

To refresh the snapshots and retrain the local ranker, run the following in
PowerShell with access to the public registries.

~~~powershell
.\.venv\Scripts\python.exe -m ml.translation.freshness
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m ml.translation.train_ranker
~~~

Project release records and the dated version snapshot are saved in
`ml/translation/artifacts/releases`. The evaluation report is in
`ml/translation/artifacts/knowledge/report.json`.

```text
Kal shaam chai pe milte hain
isko English ma convert kro
```

For editing, try `Fix my English: She dont know where he go yesterday.` or
`Make this sound professional: send me the file today`.

## Windows par app chalana

These instructions apply when selecting the optional pretrained Ollama backend.

1. Install [Ollama for Windows](https://ollama.com/download/windows) and start it.
   The first model pull downloads about 2.5 GB. See the [Qwen3 Ollama tags](https://ollama.com/library/qwen3/tags).
2. Open PowerShell in the project root and run the following. The web app uses
   the existing Django virtual environment. A fresh checkout can follow the
   [project setup](../../README.md) to create it.

   ```powershell
   $env:TRANSLATION_BACKEND = 'ollama'
   ollama pull qwen3:4b-instruct-2507-q4_K_M
   .\.venv\Scripts\python.exe manage.py runworkspace
   ```

3. Open `http://127.0.0.1:8000/translate/`. Send one of the requests above.
   The first request can take
   longer while the model loads. Later requests can run offline after the model
   has been pulled. Each message accepts up to 4,000 characters.

On Windows, if the portable Ollama executable and the Qwen3 4B Instruct
manifest are present under `ml/translation/artifacts/runtime`, leave
`TRANSLATION_BACKEND` unset and run `manage.py runworkspace`. The launcher
starts or reuses the project model on loopback port 11435. Desktop Ollama
can keep using 11434 with its own model directory. The launcher checks
the model before starting Django. To train or test the small local decoder,
explicitly select `TRANSLATION_BACKEND=scratch`. To use desktop Ollama,
select `TRANSLATION_BACKEND=ollama`. For a custom `TRANSLATION_OLLAMA_URL`, start
that Ollama server separately. If the default local connection is refused
while the workspace is running, Aster AI checks the model and reconnects to
Ollama before sending the request again. Use **Retry reply** to resend an
earlier failed turn with its original message.

The web page sends the instruction and recent turns to Django. Django validates
them, prepares the prompt and sends it to
`/api/chat` on Ollama. It renders the resulting text in the UI. With the
default loopback URL the text is processed on the same machine. A remote
`TRANSLATION_OLLAMA_URL` sends text to that server.
[Ollama chat API](https://docs.ollama.com/api/chat)

The [conversation backend](conversation.py) shares retrieval across the
message endpoint and saved chats, including streaming. Aster performs web
lookups separately from Ollama chat. Local Qwen can propose a shorter English
search when public retrieval fails. The retry must keep subject overlap and
numeric constraints. Chat history is excluded from this rewrite. Search
providers receive topic terms. Recognized translations, editing tasks,
private messages and arithmetic skip general search.

For stable questions, source extracts are passed into the model as evidence.
The app attaches the original links. If no useful source is available, Qwen
can still answer using its pretrained knowledge. It can make mistakes. For
identified current facts, Aster keeps the date checks and can show recent
headlines or say that the value could not be verified. This work changes
inference and retrieval only. It does not retrain Qwen or Scratch.

## Model kaunsa use hua

The optional Qwen backend uses `Qwen/Qwen3-4B-Instruct-2507`, a multilingual
instruction-tuned model under Apache 2.0. Ollama serves the 4-bit
Q4_K_M GGUF build of that checkpoint through Ollama. The fine-tuning scripts
load the original checkpoint through Transformers and quantize it in NF4 during
training. Serving and training use the same prompt builder. It extracts the
passage and target language for recognized explicit translation phrasings and
uses the general writing prompt for other messages. Language coverage and quality vary,
especially for low-resource languages, mixed text and Roman spellings.
During local checks the baseline changed relative dates in some Urdu and Roman
Urdu test phrases. Include these cases when evaluating an adapted model.
[Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

The included train, validation, and test files contain 17, 8, and 9 examples
for testing the workflow. The optional Ollama backend serves the pretrained checkpoint.
Qwen adapter training requires a CUDA machine with a reviewed corpus. A small
Transformer was trained locally on the example files as described below.

## Neural network kaise kaam karta hai

Qwen3-4B is a dense, decoder-only Transformer. The Qwen team first pretrained
the model family to predict the next token in large text corpora. The Instruct
checkpoint has been post-trained to follow instructions. The Qwen model card
describes the shipped checkpoint, and the technical report describes the
family's architecture, pretraining stages, and post-training recipes.
[Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[Qwen3 technical report](https://arxiv.org/abs/2505.09388)

| Concept | What it does in this project |
| --- | --- |
| Tokenization and embeddings | Qwen breaks text into subword tokens. Embeddings map token IDs to learned vectors. The CPU demo uses characters so the vocabulary is easy to inspect. |
| Causal self-attention | Each position computes query, key, and value vectors. Softmax weights the earlier positions and the current position. A causal mask blocks future tokens during training. |
| Feed-forward layers and residuals | Feed-forward layers transform each token representation. Residual connections carry the input forward with the layer's update. Qwen stacks Transformer blocks, with position encoding and normalization throughout. |
| Autoregressive decoding | The head maps hidden states to vocabulary logits. During generation the chosen token is appended, and the model repeats the process until it emits an end token or reaches the length limit. |
| Self-supervised and supervised learning | Pretraining gets its next-token targets from text itself. The adapter workflow uses reviewed instruction/answer pairs as labels. |
| Forward pass and loss | The model predicts token probabilities. Cross-entropy penalizes low probability on the correct token. In supervised fine-tuning, prompt and padding positions do not contribute to the loss. |
| Backpropagation and optimization | Gradients measure how each parameter affects loss. Adam-family optimizers update parameters using running gradient statistics. Batches, gradient accumulation, learning rate, and epochs control the updates. |
| Transfer learning and regularization | QLoRA transfers the pretrained model to these writing tasks by updating small adapters. Adapter dropout and checkpoint selection by validation loss help manage overfitting. |
| Validation and testing | Validation picks a checkpoint. The held-out test split estimates how it behaves on unseen examples. For writing, check preserved facts, grammar, style, and script as well as reference overlap. |

Convolutional networks and recurrent networks are other neural architectures.
Classification, regression, and clustering solve other common ML tasks. This
app's objective is sequence generation, where each next token is predicted over
the vocabulary. The fine-tuning command uses supervised learning.

## CPU par actual training run

`train_cpu_demo.py` builds a one-block causal Transformer with positional
embeddings, attention, a ReLU feed-forward network, residual connections,
cross-entropy, manual backpropagation and Adam. It initializes random weights,
trains on the same mixed-task data, picks the best epoch by validation loss,
and evaluates that checkpoint on the held-out split. The small corpus makes
this a learning experiment. The web chat uses the backend selected by
`TRANSLATION_BACKEND`, which defaults to Scratch.

```powershell
.\.venv\Scripts\python.exe -m pip install numpy
$env:OPENBLAS_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m ml.translation.train_cpu_demo --epochs 20 --output ml/translation/artifacts/cpu-demo-02
```

The local run trained 14,672 parameters. Validation cross-entropy fell from
4.350 to 3.029 at epoch 8, and held-out loss at that checkpoint was 3.124.
The run saved its weights, tokenizer and per-epoch metrics under
`ml/translation/artifacts/cpu-demo`. These are character-token losses on a
tiny dataset and do not measure Qwen translation quality.

## Apne data se fine-tuning

### 1. Instructions aur reference answers tayyar karo

Create `train.jsonl`, `validation.jsonl` and `test.jsonl` in a dataset
directory. Each UTF-8 line contains an instruction and a reviewed response.
Existing structured translation rows also work.

```json
{"task":"grammar","message":"Fix my English: They was late.","response":"They were late."}
```

Use the task labels `translation`, `grammar`, `rewrite`, and `clarify`.
For a follow-up, include the prior turns in `history`, with `user` and
`assistant` strings in each turn.

- Start with the language directions your users need. English → Urdu,
  Urdu → English, Roman Urdu → English and English → Roman Urdu are four
  separate directions. Include realistic spelling variants, mixed-language
  usage, names, numbers and multiline text. Use fluent reviewers and keep
  provenance and usage rights for each source.
- Include grammar-only corrections, professional or casual rewrites, and
  follow-ups. Keep dates, quantities, names, and the original speaker intact
  in reference answers. Include clarification examples for ambiguous requests.
- For better coverage, combine reviewed domain-specific pairs with appropriately
  licensed parallel data. OPUS-100 is an English-centric starting point. Review
  the terms of the underlying corpus and confirm its fit for each language
  direction. Collect human-reviewed Roman Urdu separately.
  [OPUS-100 dataset card](https://huggingface.co/datasets/Helsinki-NLP/opus-100)
- Divide the collection by document or conversation before generating reversed
  pairs or near-duplicate variants. Keep each group in one split. Reserve the
  test file until model choices are settled. The supplied validator checks
  duplicate text across splits, including text reused in the reverse direction.
  It does not identify paraphrases, so group and deduplicate at the source.

Run the validator from the project root. Replace the examples path with your
dataset path when the files are ready.

```powershell
.\.venv\Scripts\python.exe -m ml.translation.train --data-dir ml/translation/examples --check-only
```

### 2. Training environment setup karo

Install Python 3.12 on a CUDA-capable NVIDIA machine for the provided recipe.
A GPU with 16 GB VRAM is a reasonable starting point for the default 1,024-token
sequence limit. Actual use depends on the CUDA stack and sequence lengths. A
Linux CUDA machine or GPU notebook can run the same modules from the project
root. Choose the CUDA wheel command for your driver using the
[PyTorch installer selector](https://pytorch.org/get-started/locally/).
[Python downloads](https://www.python.org/downloads/)

```powershell
py -3.12 -m venv .venv-translation
$trainingPython = ".\.venv-translation\Scripts\python.exe"
```

Run the CUDA PyTorch install command from the selector using this
environment's Python (`& $trainingPython -m pip install ...`). Then run
the setup and verify that PyTorch detects CUDA.

```powershell
& $trainingPython -m pip install -r ml/translation/requirements.txt
& $trainingPython -c "import torch; print(torch.cuda.is_available())"
```

### 3. QLoRA training chalao

```powershell
$translationData = "ml/translation/examples" # Replace with your reviewed corpus path
& $trainingPython -m ml.translation.train --data-dir $translationData --output ml/translation/artifacts/run-01
```

The trainer freezes the base weights, loads them in 4-bit NF4 and trains small
LoRA matrices on the linear layers. The prompt and padded tokens are masked
from the loss. Only the reference reply and its end token contribute.
For structured translation rows, the trainer omits the source-language hint
in roughly half the prompts.
Defaults are LoRA rank 16, two epochs, learning rate 0.0002, microbatch size 1
and gradient accumulation 16. The trainer selects the checkpoint by lowest
validation loss and saves the adapter, run settings and loss metrics. If a
sample exceeds the token limit, the script reports its line so it can be split
or the limit adjusted.
[Hugging Face QLoRA documentation](https://huggingface.co/docs/bitsandbytes/main/integrations)

### 4. Base model aur adapter compare karo

Evaluate the pretrained and adapted models on the same held-out data with the
same settings. Structured translation rows use automatic source-language
detection. The reports contain chrF++ scores and counts per task and, for
structured translation rows, per language direction. Higher chrF++ reflects
greater overlap with the reference. Review meaning, omissions, script, numbers
and fluency with reviewers, especially where multiple rewrites are equally
valid. The included test file is a smoke test.

```powershell
$runPath = "ml/translation/artifacts/run-01"
& $trainingPython -m ml.translation.evaluate --data "$translationData/test.jsonl" --load-in-4bit --output "$runPath/base-test.json"
& $trainingPython -m ml.translation.evaluate --data "$translationData/test.jsonl" --load-in-4bit --adapter "$runPath/adapter" --output "$runPath/adapter-test.json"
```

### 5. Trained adapter frontend se connect karo

Install the project requirements into the Python 3.12 model environment for local adapter
serving, then select the Transformers backend. Set
`TRANSLATION_HF_MODEL` if you trained with a different Qwen checkpoint.
Using 4-bit mode keeps serving closer to the evaluation setup. Both the
original weights and adapter must be available to the model process.

```powershell
& $trainingPython -m pip install -r requirements.txt
$env:TRANSLATION_BACKEND = "transformers"
$env:TRANSLATION_ADAPTER = "$runPath/adapter"
$env:TRANSLATION_LOAD_IN_4BIT = "1"
& $trainingPython manage.py runserver --noreload
```

Visit `/translate/` again. The first request loads the weights and adapter.
Apply pending Django migrations in the serving environment before starting it.
