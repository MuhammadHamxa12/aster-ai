# Workspace and API

[Aster AI](../README.md) / Workspace

## Run Aster AI

For a new installation with desktop Ollama, follow the [quick start](../README.md#run-aster-ai). If the portable runtime or a trained Scratch checkpoint is already installed, launch the workspace from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe manage.py runworkspace
```

Open [Aster AI](http://127.0.0.1:8000/translate/). Stop with Ctrl+C. To use
a different port, append `127.0.0.1:8010` to the command. Restart after
changing settings or checkpoints. This command starts a development server.

For automatic selection leave `TRANSLATION_BACKEND` unset. The bundled
runtime uses `127.0.0.1:11435`, separate from desktop Ollama on port 11434.
An explicit backend selection takes precedence. Plain Django `runserver`
does not perform portable model discovery. See the [Ollama setup](../ml/translation/README.md#windows-par-app-chalana)
for an installation without portable files.

### Train Aster Scratch on Windows

Use Python 3.13 for compatibility with the training lab. The following commands create a virtual environment, apply migrations and train a CPU checkpoint without Ollama or an API key. For an existing environment, set `$py` to the interpreter path and start at the `$artifacts` line.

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
also included a dated release snapshot. See [Scratch training](../ml/translation/README.md#train-aster-from-scratch)
for that option. Use a new output directory for later experiments.
For the trained search index, follow [vector database setup](../ml/translation/RAG.md).

## How answers work

The [browser UI](../apps/translation/templates/translation/workspace.html) and
[JavaScript client](../static/js/translation.js) share the
[Django workspace](../apps/translation/workspace.py). The historical route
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
  for the current prepared text. A single character can use multiple bytes.
  Older turns and supporting excerpts only fit when space remains.

### Request routing

1. [Prompt handling](../ml/translation/prompt.py) recognizes explicit translation
   requests. Other requests use the general writing prompt.
   Structured translation requests go to the model.
2. Chat checks [release notes](../ml/translation/release_notes.py). Scratch and
   Transformers can serve reviewed lessons, roadmaps, definitions and
   [registry checks](../ml/translation/freshness.py). The [Ollama conversation
   flow](../ml/translation/conversation.py) also checks releases and registries.
3. For other eligible public questions, all three backends try
   [live lookup](../ml/translation/live_sources.py) before the local vector index.
   Aster checks [publisher documentation](../ml/translation/docs_search.py)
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
4. For stable questions without a web result, [local retrieval](../ml/translation/rag.py)
   searches the public snapshot. The default response is a linked excerpt.
   With Transformers and `ASTER_RAG_GENERATE=1`, retrieved passages enter
   the generation prompt. A model error falls back to the excerpts.
5. Local Ollama can reformulate a missed public search once, using just
   the public topic terms. On ordinary questions it generates a reply from
   the retrieved evidence and recent turns, or from model knowledge if the
   lookup misses. A model-only answer has no source links. For detected
   time-sensitive facts Aster returns dated results or discloses a failed
   check. Related headlines alone may not establish an exact current value.
6. If earlier routes have no answer, [passage ranking](../ml/translation/knowledge.py)
   can add a local reference before [model inference](../ml/translation/runtime.py).
   Scratch can decline an incomplete or low-confidence reply. A source link
   identifies the evidence supplied. It cannot guarantee the answer is correct.

### Chat API

Use Django session cookies and CSRF protection for writes. The
[route definitions](../apps/translation/urls.py) use the `/translate/` prefix.

| Route under `/translate/` | Purpose |
| --- | --- |
| `api/` | POST `{"message":"Explain supervised learning"}` with optional history, or structured translation fields. This endpoint does not create a saved chat. |
| `workspace/chats/` and `workspace/chats/<id>/` | Create, list, search, read, update and delete chats. |
| `workspace/chats/<id>/reply/`, `stop/` and `export/` | Send a message with a unique request ID, stop a reply or download Markdown. |
| `workspace/projects/` and `workspace/projects/<id>/` | List, create, rename and delete projects. |
| `workspace/orders/<id>/` | Read the signed-in owner's item count and promised delivery date. Refund status is unknown. This separate database read does not send orders to the model. |

### Configuration and data boundaries

Set process environment variables before startup. [.env.example](../.env.example)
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
| `TRANSLATION_OLLAMA_MODEL`, `TRANSLATION_OLLAMA_URL`, `TRANSLATION_TIMEOUT` | [Optional Ollama setup](../ml/translation/README.md#windows-par-app-chalana). A remote URL sends prompts and context to that server. |

Live lookup can send extracted terms to third parties. Avoid including
private material in search questions. Local model selection alone does
not guarantee offline operation. The vector snapshot is shared across
users. Only import reviewed public documents. Chat history stays separate
from the index and does not automatically update model weights.

## Deployment settings

Set `DJANGO_SETTINGS_MODULE=config.settings.production`, a unique `DJANGO_SECRET_KEY`, and comma-separated `DJANGO_ALLOWED_HOSTS`. Use the SMTP settings in `.env.example` when email delivery is needed. Run migrations and `collectstatic` using the deployment settings, then configure the hosting environment to serve the collected files at `/static/`. The current database configuration uses SQLite and requires a persistent writable volume if deployed with those defaults.
