# Aster AI

Aster AI is a multilingual assistant for research, writing and translation. It pairs a Django chat workspace with local language models, live web search and a searchable collection of public documents. Each conversation keeps its own history, and readers can open the sources behind a response.

[Quick start](#run-aster-ai) · [Architecture](#how-answers-work) · [Retrieval results](#retrieval-results) · [Model training](#model-training) · [API reference](docs/workspace.md#chat-api)

## How answers work

Aster routes each request according to what the user needs. A question about a software release needs dated evidence. A request to rewrite a paragraph can go directly to the selected model.

| Request | How Aster handles it |
| --- | --- |
| **Current facts** | Checks release notes, package registries or dated web results. If a current fact cannot be verified, Aster reports the gap and skips the static index. |
| **Research and explanations** | Searches public sources, then checks the local index for stable topics when needed. Depending on the backend, Aster returns linked excerpts or generates a response using the retrieved passages. |
| **Writing and translation** | Sends the text and instructions to the selected model. Recognized writing tasks skip general web search. |
| **Follow-up questions** | Uses recent turns from the active conversation within the model's context limit. Starting a new chat resets that context. |

The [Django workspace](apps/translation/workspace.py) stores messages, sources and reply status. Users can search, pin, archive and export conversations, or group them into projects. With Ollama, replies stream to the browser and users can stop generation.

> **Privacy**
>
> Live search can send extracted terms to external providers even when the model runs locally. A remote model endpoint also receives prompts and context. Review the [configuration and data boundaries](docs/workspace.md#configuration-and-data-boundaries) before working with sensitive data.

## Retrieval results

Aster uses **hybrid search** to find passages for retrieval-augmented generation (RAG). SQLite FTS5 ranks keyword matches with BM25. A PyTorch encoder represents questions and passages as vectors, and sqlite-vec finds similar passages by cosine distance. Reciprocal rank fusion combines the two ranked lists.

On **1,655 held-out SQuAD questions** over **387 text chunks**, the expected passage appeared in the top five results for **96.07%** of questions.

| Metric | Result | What it measures |
| --- | ---: | --- |
| Recall@1 | 83.99% | How often the expected passage ranked first |
| Recall@5 | 96.07% | How often it appeared in the first five results |
| MRR@5 | 0.8895 | Mean reciprocal rank of the first correct result, with zero for a miss in the top five |

This benchmark measures passage retrieval only. Answer quality and retrieval across the full 23,492-chunk snapshot require separate evaluation.

[Build the index](ml/translation/RAG.md) · [Inspect the evaluation code](ml/translation/evaluate_rag.py) · [Review the experiments](docs/training.md#what-the-tests-measure)

## Run Aster AI

### First setup on Windows

For general chat, install Python 3.13 and start Ollama Desktop. From the repository root in PowerShell, create the environment, initialize the database and download Qwen3 4B Instruct.

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py manage.py migrate
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

### Start the workspace

Run these commands in the same PowerShell window or in a new session from the repository root.

```powershell
$env:TRANSLATION_BACKEND = 'ollama'
.\.venv\Scripts\python.exe manage.py runworkspace
```

Open [Aster AI](http://127.0.0.1:8000/translate/) and start a chat. Press **Ctrl+C** to stop the development server.

- **Portable installation** — Leave `TRANSLATION_BACKEND` unset. On Windows, `runworkspace` detects the portable Ollama executable and Qwen manifest and uses port `11435`.
- **CPU training without Ollama** — Follow the [Aster Scratch setup](docs/workspace.md#train-aster-scratch-on-windows). Without a portable installation or an explicit backend, the launcher expects a trained Scratch checkpoint.
- **Local document search** — [Build the vector database](ml/translation/RAG.md) to enable hybrid retrieval. Generated model weights, index files and chat history are excluded from Git.

## Model training

| Component | Implementation and scope |
| --- | --- |
| **Chat generation** | Qwen3 4B Instruct runs through Ollama. The Hugging Face Transformers backend can load a separate model and a compatible adapter. |
| **Retrieval encoder** | A shared PyTorch encoder with 3.15 million parameters learned from 87,590 SQuAD questions and 18,896 passages through contrastive learning. |
| **Aster Scratch** | An experimental 86,917-parameter Transformer trained from random weights in NumPy. It predicts the next UTF-8 byte using masked self-attention. |
| **Fine-tuning experiments** | The training lab covers supervised fine-tuning, LoRA and preference optimization. The QLoRA trainer supports 4-bit NF4 configuration. GPU training remains unverified. |

### Human feedback and RLHF

The lab evaluates preference learning with synthetic pairs. Human-ranked policy training remains future work. Chat history is stored separately and does not automatically update model weights.

## Developer resources

| Guide | Contents |
| --- | --- |
| [Workspace and API](docs/workspace.md) | Startup, model selection, request routing, session handling, endpoints and deployment |
| [Training and evaluation](docs/training.md) | Model architecture, training commands, benchmarks, limitations and planned work |
| [Hybrid retrieval](ml/translation/RAG.md) | Corpus preparation, encoder training, SQLite indexing and evaluation |
| [Delivery risk service](docs/delivery-risk.md) | Independent order prediction project with a FastAPI inference service and Django integration |
| [Contributing](CONTRIBUTING.md) | Branches, changes and pull requests |

Run the Django test suite from the repository root after installing the application dependencies.

```powershell
.\.venv\Scripts\python.exe manage.py test --settings=config.settings.test
```
