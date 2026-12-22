# ReID Surveillance: Face-Based Person Re-Identification

Search a face photo against indexed CCTV footage and get back every camera, location and timestamp where that person appeared.

Videos are processed in the background: **YOLOv8** finds people, **DeepSORT** tracks them, **InsightFace (RetinaFace-family detector + ArcFace `w600k_r50`)** produces 512-d face embeddings, and **FAISS** stores them for cosine-similarity search. A **FastAPI** backend serves a **React** dashboard. Users mark each search result Correct or Wrong, and those labels are stored for later fine-tuning.

![How the pipeline works](docs/images/pipeline-animation.gif)

*Animated walkthrough: camera feeds, frame sampling, detect/track/embed, storage, then a query photo through the CNN to a ranked match. The interactive version with a timeline is [`docs/pipeline-animation.html`](docs/pipeline-animation.html); re-render the GIF with `python scripts/render_animation.py`.*

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["React + Vite dashboard (port 5173)"]
        T1["Search Person"]
        T2["Ingest CCTV"]
        T3["Fine-Tune"]
    end

    subgraph API["FastAPI backend (port 8000)"]
        R1["/api/search"]
        R2["/api/ingest"]
        R3["/api/feedback"]
        R4["/api/retrain"]
        R5["/api/stats"]
        SF["/api/crops (static files)"]
    end

    subgraph ING["Ingestion pipeline (background thread)"]
        direction TB
        V["Video frames<br/>every 5th frame"] --> Y["YOLOv8n<br/>person detection, conf 0.80"]
        Y --> D["DeepSORT<br/>track IDs"]
        D --> C["Crop filter<br/>min 60x40 px, not flat"]
        C --> F["InsightFace buffalo_l<br/>face detect + ArcFace 512-d"]
        F --> B["Best crop per track<br/>score = det_score x face area"]
    end

    subgraph STORE["Storage (data/)"]
        FX[("FAISS IndexFlatIP<br/>+ metadata.pkl")]
        CR[("crops/<br/>face+bust JPEGs")]
        UP[("uploads/<br/>source videos")]
        FB[("feedback/feedback.jsonl")]
        QR[("feedback/queries/<br/>query images")]
    end

    subgraph FT["finetune/ (offline, CLI)"]
        TR["train.py<br/>ResNet50 + ArcFace loss"]
        EX["export_model.py"]
    end

    T2 -->|"video, camera_id, location"| R2
    T1 -->|"face photo"| R1
    T1 -->|"Correct / Wrong"| R3
    T3 -->|"Start Fine-Tuning"| R4
    T3 --> R5

    R2 --> UP
    R2 --> V
    B --> CR
    B -->|"embedding + camera, location, time"| FX

    R1 -->|"embed query face"| F
    R1 --> QR
    R1 -->|"top-k search"| FX
    FX -->|"matches"| R1
    SF --> CR

    R3 --> FB
    R4 -->|"re-embed all crops, rebuild"| FX
    R4 --> CR
    R5 --> FX
    R5 --> FB

    CR -.->|"per-identity folders"| TR
    TR --> EX
```

**Ingest flow.** The upload is saved to `data/uploads/`. A background thread then samples every 5th frame and detects people with YOLOv8n. DeepSORT assigns each person a track ID. Each crop goes through InsightFace, which scores it by `det_score x face area`. Only the best crop per track is kept. After the whole video is read, one face+bust crop per track is saved to `data/crops/`. Its embedding and metadata (camera, location, timestamp, video, track ID) go into FAISS, and the index is written to `data/faiss_index/`.

**Search flow.** The query photo goes through the same InsightFace model to get a 512-d embedding. FAISS returns the top 30 matches by inner product on L2-normalised vectors, which equals cosine similarity. Search stays available while a video is being ingested, because the vector store is guarded by a lock.

---

## How to use it

### 1. Search a person

Upload a photo with a clearly visible face, then click **Search All Cameras**. Matches appear below.

![Search by face](docs/images/search-person.png)

Each result card shows the match crop, camera ID, similarity (%), location, the time offset into the source video, and **Correct / Wrong** buttons. Each click is saved to `data/feedback/feedback.jsonl`.

![Search results](docs/images/search-results.png)

### 2. Ingest CCTV footage

Choose a video, enter a **Camera ID** and **Location**, and start ingestion. The job runs in the background and you can keep searching while it works. The page polls `/api/ingest/status/{job_id}` and shows the elapsed time and the total number of persons indexed.

![Ingest CCTV](docs/images/ingest-cctv.png)

### 3. Fine-Tune tab

The tab shows the ArcFace fine-tuning setup (backbone, frozen and unfrozen layers, hyperparameters) and a summary of the training data: identity classes, training samples, source videos and feedback labels.

![Fine-tune model features](docs/images/finetune-model-features.png)

![Start fine-tuning](docs/images/finetune-start.png)

> **What the button does today:** **Start Fine-Tuning** calls `POST /api/retrain/start`. That endpoint re-embeds every image in `data/crops/` with the current ArcFace model and rebuilds the FAISS index, keeping each crop's camera, location and timestamp. It does not run gradient training, and the epoch counter on the page is only a visual animation. Actual training lives in `finetune/` and runs from the command line (see below).

---

## Models and settings

| Stage | Model / method | Settings (from the code) |
|---|---|---|
| Person detection | YOLOv8n (`yolov8n.pt`), class `person` | confidence 0.80, CUDA when available |
| Tracking | DeepSORT (`deep-sort-realtime`) | `max_age=30`, `nn_budget=100`, MobileNet appearance embedder |
| Crop filter | Size and aspect check | skip crops smaller than 60 x 40 px or wider than 2x their height |
| Face detect + embed | InsightFace `buffalo_l` (ArcFace `w600k_r50`) | `det_size` 640 x 640, face score at least 0.60, face at least 20 x 20 px |
| Best-crop rule | One crop per track | highest `det_score x face area` over the whole video |
| Index | FAISS `IndexFlatIP` | 512-d, exact search, cosine similarity |
| Frame sampling | `FRAME_SKIP` in `backend/app/config.py` | every 5th frame |
| Search | `TOP_K` in `backend/app/config.py` | 30 results by default, 1 to 100 via `?k=` |

---

## Evaluation on real feedback labels

People marked 139 unique search results Correct or Wrong on the Search page (58 correct, 81 wrong, 4 query people, footage from one campus). `eval/evaluate_feedback.py` re-embeds every query and crop with the deployed model and scores the cosine similarity against those human labels. Full report: [`eval/results/feedback_eval.md`](eval/results/feedback_eval.md).

| Metric | Value |
|---|---|
| Precision of the top-30 results people labelled, as shown | 41.7% |
| ROC-AUC, cosine similarity separating correct from wrong | 0.758 |
| TAR at FAR 1% (zero false accepts out of 81) | 67.2% |
| F1-optimal similarity threshold | 0.245: precision 97.6%, recall 69.0% |
| Mean AP when the labelled results are re-ranked by similarity | 0.857 |

What this shows: the search returns a fixed top-30 with no cut-off, so most wrong results are low-similarity filler. A threshold near 0.25 would have removed almost all wrong matches (1 false accept in 81) while keeping 69% of correct ones. 24 of the 139 crops had no face the detector could find on re-embedding, which caps recall. These are small numbers from one deployment, not a benchmark result.

```bash
python -m eval.evaluate_feedback   # writes eval/results/feedback_eval.{md,json}
```

`eval/metrics.py` also provides Rank-k (CMC), mAP and TAR@FAR for a standard probe/gallery benchmark with identity labels, so the same code can score a public surveillance-face dataset.

---

## Fine-tuning module (`finetune/`)

A standalone PyTorch module that fine-tunes the ArcFace backbone with an additive angular margin loss.

| Item | Value |
|---|---|
| Backbone | ArcFace iResNet-50 (`w600k_r50`), converted from InsightFace's ONNX file to PyTorch with `onnx2torch` (exact pretrained weights); last 16 of 53 conv layers and the embedding head unfrozen |
| Head / loss | ArcFace margin head, margin 0.5, scale 64, dropout 0.4 |
| Optimizer | AdamW, LR 3e-4 for the head and 0.1x that for the backbone, weight decay 5e-4 |
| Scheduler | CosineAnnealingLR, `T_max=12`, `eta_min=1e-6` |
| Training | 12 epochs, batch size 32, AMP, gradient clipping 1.0, early stopping (patience 3, on validation accuracy) |
| Augmentation | RandAugment (n=2, m=9), horizontal flip, color jitter, 112 x 112 aligned faces normalised to (x - 0.5) / 0.5 as ArcFace expects |
| Split | random 80 / 20 train / validation |

```bash
cd finetune
pip install -r requirements.txt

python build_dataset.py            # Correct-labelled feedback -> aligned faces per identity
python train.py --data_dir ../data/finetune_dataset --epochs 12 --lr 3e-4
python evaluate.py --model_path checkpoints/best_model.pth
python export_model.py --checkpoint checkpoints/best_model.pth --output ../ml/weights/
```

`build_dataset.py` turns the human feedback into training data: each query person's Correct-labelled crops become one identity folder of ArcFace-aligned 112 x 112 faces (current labels give 55 faces across 4 identities). That is enough to exercise the loop, not to train a better model: more labelled identities are needed before fine-tuning can beat the pretrained weights, and any gain should be checked with `python -m eval.evaluate_feedback`. The exported weights are not loaded by the inference pipeline automatically.

Earlier versions loaded the backbone with `insightface.model_zoo.get_model`, which returns an ONNX Runtime session with no trainable parameters, and normalised with ImageNet statistics. Both are fixed.

---

## Quick start

### Prerequisites

- Python 3.11
- Node.js 18+
- An NVIDIA GPU is recommended. The detector uses CUDA when available, and InsightFace is initialised with `ctx_id=0` in `ml/inference/face_reid.py`, so change that value to `-1` for CPU-only use.

### Install

```bash
git clone https://github.com/oddproblem/Re-id.git
cd Re-id

python -m venv venv
venv\Scripts\activate            # Windows (use: source venv/bin/activate on Linux/macOS)
pip install -r requirements.txt

cd frontend
npm install
cd ..
```

For CUDA builds of PyTorch, use the index URL from the comment in `requirements.txt`. On Windows, `insightface` may need a prebuilt wheel for your Python version if it fails to build.

The `buffalo_l` model pack is downloaded by InsightFace on first run (to `~/.insightface/models`), and Ultralytics fetches `yolov8n.pt` if it is not in the working directory.

### Run

```bash
# Terminal 1: API (from the project root)
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2: UI
cd frontend
npm run dev
```

Open http://localhost:5173. The Vite dev server proxies `/api` to port 8000. API docs are at http://localhost:8000/docs. On Windows, `start.bat` starts both. See [SETUP.md](SETUP.md) for more detailed Windows setup notes.

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/ingest/` | Upload a video (`file`, `camera_id`, `location`). Returns a `job_id` immediately. |
| `GET` | `/api/ingest/status/{job_id}` | Job state (`queued`, `processing`, `done`, `error`), duration, result, index size. |
| `GET` | `/api/ingest/jobs` | All ingestion jobs. |
| `POST` | `/api/search/?k=30` | Upload a face image. Returns the top-k matches with score and metadata. |
| `POST` | `/api/feedback/` | Record a Correct / Wrong label for a result. |
| `GET` | `/api/feedback/stats` | Totals and the share marked correct. |
| `POST` | `/api/retrain/start` | Start re-embedding all crops and rebuilding the index. |
| `GET` | `/api/retrain/status` | Re-index state and result. |
| `GET` | `/api/stats/` | Persons indexed, videos, crops, feedback and disk usage. |
| `GET` | `/api/crops/<file>` | Saved crop images. |

---

## Tests

```bash
cd backend
PYTHONPATH="..:." pytest -q tests     # 15 tests, about 3 s, no GPU or model download
```

The tests fake the YOLO / DeepSORT / InsightFace models so they run anywhere, including GitHub Actions on every push:

- `unit/test_faiss_store.py`: ranking and metadata, save/load, rebuild, concurrent add + search under the lock
- `unit/test_eval_metrics.py`: ROC-AUC, TAR@FAR, F1 threshold, AP, Rank-k, mAP
- `integration/test_api.py`: search ranking and crop URLs, invalid image, no face found, feedback persistence and stats, payload validation

`ml/tests/test_mock_video.py` is a manual smoke test that needs the real models.

---

## Project structure

```
backend/
  app/
    main.py                 FastAPI app, CORS, routers, static crops
    config.py               Paths, FRAME_SKIP, TOP_K, EMBEDDING_DIM
    api/                    ingest, search, feedback, retrain, stats
    services/
      pipeline_service.py   Lazy singletons: pipeline, extractor, FAISS store
ml/
  inference/
    pipeline.py             IngestionPipeline: detect, track, best crop, embed, index
    detector_inference.py   YOLOv8 person detector
    tracker_inference.py    DeepSORT wrapper
    face_reid.py            InsightFace face detection + ArcFace embedding
  models/embeddings/
    faiss_index.py          Thread-safe FAISS store with disk persistence
frontend/src/
  App.jsx                   Tabs and live stats badges
  pages/                    SearchPage, IngestPage, RetrainPage
  components/ResultCard.jsx Match card with feedback buttons
finetune/                   ArcFace fine-tuning (build_dataset, train, evaluate, export)
eval/                       Metrics + evaluation on human feedback labels (results/ holds the report)
scripts/                    Model download, test video generator, import checks
docs/images/                README screenshots
data/                       Runtime data (git-ignored): uploads, crops, FAISS index, feedback
```

---

## Known limitations

- **Face confidence** on the result cards is the stored quality score (`det_score x face area in pixels`) printed with a `%` sign. That is why the screenshots show values like `44760%`. It is not a probability.
- **Fine-Tune tab vs. `finetune/`:** the tab re-indexes crops only (see above). Training is a separate CLI step.
- **Small evaluation set.** The feedback evaluation covers 139 labelled pairs and 4 people. No public benchmark (Rank-1 / mAP) has been run yet.
- **No similarity cut-off.** Search always returns the top-k. The evaluation suggests a threshold near 0.25 cosine; it is not applied in the API yet.
- **Face-only matching.** A person whose face is not visible to the detector is not indexed. Search returns the top-k nearest vectors even when none is a true match, so use the Correct / Wrong feedback to judge results.
- Ingestion job state is held in memory and is lost on server restart. The FAISS index itself is persisted.

---

## Privacy

This system matches faces of real people. The `data/` folder (videos, crops, query images, feedback) and model weights are excluded from git. Only use it on footage you are authorised to process, and follow the privacy rules that apply to you.
