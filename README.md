# Steel defects

Detection of surface defects on steel sheet images (10 defect classes, [GC10-DET](#data-and-model)) served as an asynchronous web service with an operator UI and an inspection journal.

An operator uploads a photo of a steel sheet and gets the defects found - class, confidence and bounding box - drawn over the image and listed in a table. Every inspection is stored in PostgreSQL and can be browsed later.

![Operator UI: detected defects with boxes, table and summary](docs/images/ui.png)

**Stack:** YOLO26s · FastAPI · PostgreSQL 18 + SQLAlchemy 2 (async) + Alembic · Gradio · Docker Compose · pytest · GitHub Actions

> Coursework report: [docs/report.md](docs/report.md); progress reports: [docs/reports/](docs/reports/).

## Architecture

```mermaid
flowchart LR
    user([Operator / browser]) -->|":7860"| ui["ui - Gradio"]
    client([curl / script]) -->|":8000"| app
    ui -->|"HTTP /predict, /history"| app["app - FastAPI"]
    app -->|"thread pool + semaphore"| det["Detector (YOLO26s)"]
    app -->|"async SQLAlchemy"| db[("db - PostgreSQL 18")]
```

- `ui` is a plain HTTP client of the API: it sends the original image bytes and renders the JSON answer.
- `app` decodes the image, runs the model in a thread pool (one inference at a time, so the event loop and `/health` stay responsive) and writes the inspection with its detections in one transaction.
- The service depends only on the `Detector` protocol, so another model (e.g. RF-DETR, ONNX) can be plugged in through the factory without touching the endpoints, the journal or the UI.

## Quick start (Docker)

Requirements: Docker with the Compose plugin.

```bash
git clone https://github.com/MuratRe/steel-defects.git
cd steel-defects

# 1. Settings: set POSTGRES_PASSWORD (required)
cp .env.example .env
#    then edit .env: POSTGRES_PASSWORD=<any password>

# 2. Model weights (~20 MB) from the GitHub release
mkdir -p models
curl -L -o models/yolo26s-gc10-l1.pt \
  https://github.com/MuratRe/steel-defects/releases/download/v0.1.0/yolo26s-gc10-l1.pt

# 3. Run everything
docker compose up --build
```

Then open:

| What | URL |
|---|---|
| Operator UI | http://127.0.0.1:7860 |
| API docs | http://127.0.0.1:8000/docs |

On start the `app` container applies the database migrations, loads the model and only then opens the port; `ui` waits until `app` is healthy. The first request after start takes ~2–3 s (model warm-up), next ones ~150 ms on CPU.

Try it with the sample image `tests/fixtures/welding_line.jpg`, or from the command line:

```bash
curl -F "file=@tests/fixtures/welding_line.jpg" http://127.0.0.1:8000/predict
curl "http://127.0.0.1:8000/history?limit=5"
```

**Without the weights:** add `STEEL_DETECTOR=fake` to `.env`. The whole system (UI, API, journal) works, but the boxes are fixed fake ones, not model predictions.

**Stop:** `docker compose down` keeps the journal; `docker compose down -v` deletes it (the database volume).

## Development

Requirements: [uv](https://docs.astral.sh/uv/), Docker (for PostgreSQL).

```bash
uv sync                                   # Python 3.12 + dependencies (CPU-only torch)
uv run pre-commit install                 # ruff, mypy and hygiene checks on every commit
docker compose up -d db                   # PostgreSQL on 127.0.0.1:5433

uv run alembic upgrade head               # create the tables
uv run uvicorn steel_defects.api.app:create_app --factory --reload   # API on :8000
uv run python -m steel_defects.ui         # UI on :7860
```

### Tests

Database tests run against a separate database `steel_test` on the same server (they truncate tables, the working journal is never touched). Create it once - and again after `docker compose down -v`, which deletes it together with the volume:

```bash
docker compose exec db sh -c 'createdb -U "$POSTGRES_USER" steel_test'
uv run pytest -m "not slow"               # "slow" tests need the real weights
```

CI runs ruff, ruff format, mypy, the migrations check and the tests with a PostgreSQL service container.

### Configuration

All settings come from environment variables or `.env` (see [.env.example](.env.example)):

| Variable | Default | Meaning |
|---|---|---|
| `STEEL_DETECTOR` | `yolo` | `yolo` or `fake` |
| `STEEL_WEIGHTS` | `models/yolo26s-gc10-l1.pt` | path to the weights |
| `STEEL_CONF_THRESHOLD` | `0.3` | confidence threshold (max F1 on validation) |
| `STEEL_IMGSZ` | `640` | inference size, must match training |
| `STEEL_DEVICE` | `cpu` | `cpu`, `0`, … |
| `STEEL_MAX_IMAGE_BYTES` | `10485760` | upload limit (larger -> 413) |
| `STEEL_DB_HOST` / `STEEL_DB_PORT` | `127.0.0.1` / `5433` | database address (`db` / `5432` inside Compose) |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `steel` / - / `steel` | shared by the database container and the service |

## Data and model

- **Data:** GC10-DET - 2 294 grayscale images 2048×1000, 10 classes; mirror on [Roboflow Universe](https://universe.roboflow.com/nanjing-university-of-information-science-and-technology/gc10-det-zukta) (version 5, COCO), license **CC BY 4.0**. Original paper: Lv et al., *Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network*, Sensors 2020. Details: [docs/data.md](docs/data.md).
- **Split:** own stratified split train / val / test = 1606 / 344 / 344 (`seed=0`, stratified by the rarest class in an image) - `scripts/make_split.py`.
- **Model:** YOLO26s, Ultralytics 8.4.225, `imgsz=640`, 100 epochs, default recipe, trained on Kaggle (T4) - [notebooks/train_yolo26s.ipynb](notebooks/train_yolo26s.ipynb).
- **Result (test, single run):** mAP50 **0.692**, mAP50-95 **0.362**. Strong classes: welding_line, punching_hole (AP50 ≈ 0.95); weak: rolled_pit, inclusion (few or small examples). Per-class table and analysis - in the report.

## Project structure

```
src/steel_defects/
  data/        COCO -> YOLO converter, classes, stratified split
  detector/    Detection, Detector protocol, YoloDetector, FakeDetector
  preprocess.py  image decoding (same OpenCV as in training)
  api/         settings, detector factory, schemas, FastAPI app
  journal/     SQLAlchemy models and repository
  ui.py        Gradio UI (HTTP client of the API)
migrations/    Alembic migrations
scripts/       data conversion, split, CPU latency benchmark
tests/         data, detector, API, journal (PostgreSQL), UI
docs/          data provenance, decisions, reports
```

## Limitations

- One inference at a time on CPU (~6–7 images/s); first request after start is slow (warm-up).
- Baseline model with the default recipe; small and rare defect classes are weak.
- Containers run as root; the database port is published to `127.0.0.1` for local development.

## License

No license has been chosen for the code yet. The dataset is CC BY 4.0 (attribution above). Ultralytics YOLO is AGPL-3.0.

---
<sub>Built with FastAPI, YOLO and a lot of coffee. [Training tips that actually work](https://www.youtube.com/watch?v=dQw4w9WgXcQ).</sub>
