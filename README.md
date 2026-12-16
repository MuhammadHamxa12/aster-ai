# Aster AI

Aster AI is a local Django chatbot and project workspace. Its default backend
uses a small experimental Transformer trained from scratch with NumPy.
This repository also includes an order API and an ML inference service.
See the [contribution workflow](CONTRIBUTING.md) for branches and pull requests.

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
|   `-- orders/
|       |-- http/
|       |-- integrations/
|       |-- models/
|       |-- migrations/
|       `-- tests/
|-- inference/
|-- ml/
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

Use Python 3.12 through 3.15 with SQLite 3.31 or newer. If a virtual environment is needed, create it with `python -m venv .venv`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe manage.py migrate
.\.venv\Scripts\python.exe manage.py createsuperuser
.\.venv\Scripts\python.exe manage.py runserver
```

Open [Django Admin](http://127.0.0.1:8000/admin/). Verify the scaffold with `manage.py check`. When tests are added, run `manage.py test --settings=config.settings.test` to use an in-memory database and email backend.

## AI writing workspace

See [Hybrid search and vector database](ml/translation/RAG.md) for index
building, encoder training, evaluation, public document imports and local startup.

The [PyTorch and Hugging Face training lab](ml/translation/lab/README.md)
includes the Roman Urdu guide exercises, local checkpoints, reproducible
training commands and a [record of CPU results](ml/translation/lab/RESULTS.md).
Lab outputs stay outside Git. Selecting a different chat model is explicit.

For chat, train the model with the [scratch training guide](ml/translation/README.md#train-aster-from-scratch),
then run `manage.py runworkspace`. It checks the checkpoint before starting Django.

Open `/translate/` for the Aster AI workspace. It saves chats in the database
and includes project folders, pins, search, archive, and Markdown export.
The scratch model is a CPU-scale experiment. The workspace also supports an
explicitly configured [Ollama or Qwen fine-tuning workflow](ml/translation/README.md#windows-par-app-chalana).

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
