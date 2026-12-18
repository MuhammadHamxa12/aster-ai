# Aster hybrid retrieval

The default workspace runs Aster Scratch. It checks public reference notes
and live registries, then tries live web retrieval on eligible questions.
Stable questions that still need an answer fall back to a persistent
SQLite database. SQLite FTS5 ranks keywords with BM25. sqlite-vec retrieves the
40 closest document vectors by cosine distance. Reciprocal rank fusion,
term coverage and sentence scoring rank the passages. The default answer
shows linked excerpts. Set `ASTER_RAG_GENERATE=1` with a tested Transformers
checkpoint for generation from those passages. The model can misinterpret
a source. The links let readers check it.

Time-sensitive questions use the existing live providers. If these cannot
verify a recent answer, a snapshot or a model prediction should not be
treated as current. Coverage depends on provider availability, dates and
query detection. The local index is shared across users. Only index public,
reviewed material. Neither chat messages nor live results are added to it.

## Existing local installation

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe manage.py runworkspace
```

Open [Aster AI](http://127.0.0.1:8000/translate/). The server checks the
Scratch checkpoint before starting. Stop with Ctrl+C.

## First setup and rebuilding

Create the project environment and run migrations using the [project
instructions](../../README.md). Follow [Scratch setup](README.md#train-aster-from-scratch)
to download SQuAD dev and train the chat model. Install the separate
[training environment](lab/README.md) for PyTorch. Leave the server stopped
while replacing a snapshot on Windows.

```powershell
$py = '.\.venv\Scripts\python.exe'
$lab = '.\ml\translation\artifacts\lab-env\Scripts\python.exe'
$root = 'ml/translation/artifacts'
uv pip install --python $py -r requirements.txt
Invoke-WebRequest -UseBasicParsing -Uri https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json -OutFile "$root/squad-train-v1.1.json"
& $lab -m ml.translation.train_encoder
& $py -m ml.translation.vector_db
& $py -m ml.translation.evaluate_rag
& $py -m ml.translation.vector_db --query "how do solar cells convert light"
& $py manage.py runworkspace
```

[SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) supplies public
Wikipedia passages and human-written questions under CC BY-SA 4.0.
Training uses a shared 32,768 by 96 embedding table for words and character
four-grams. Each batch pairs questions with passages, using other passages
as negatives in both directions. SparseAdam updates the weights. Validation
MRR@5 selects the checkpoint, including the initial projection as a baseline.
Use `--device cuda` only with compatible PyTorch and hardware. Without the
train file the trainer uses the train partition of the dev corpus. Without a
saved encoder the indexer uses a seeded projection. It prints which was used.

The evaluator builds a separate index over held-out articles. It checks if
the expected source paragraph contains the retrieved chunk. These metrics
measure passage retrieval, not final answer accuracy or freshness. Reports
live under `artifacts/knowledge/encoder*.json`.

## Add public documents

```json
{"title":"Example title","url":"https://example.org/reference","text":"Reviewed public passage.","aliases":"alternative terms","roman_urdu":"Optional reviewed translation."}
```

Use one record per line. Run `python -m ml.translation.vector_db --add public.jsonl`
with the project environment. Repeat `--add` for every file to keep on
each rebuild. The indexer splits long text, removes duplicate chunks and
stores the encoder and source records together. It replaces the previous
database only after a complete build. Use an equivalent short Roman Urdu
excerpt for a single passage. URLs are citations and are not fetched during
import. Only configure `ASTER_VECTOR_DB` to point to a trusted local database.

Set `ASTER_VECTOR_SEARCH=0` to disable this retrieval step. Set
`ASTER_LIVE_SOURCES=0` to disable general web searches and release notes.
Package registry checks can still make network requests. A missing vector
database leaves the existing answer routes available. sqlite-vec requires
SQLite extension loading and FTS5. No separate database server is needed.
