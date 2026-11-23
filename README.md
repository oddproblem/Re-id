# Person Re-Identification and Tracking System

**Architecture:** Video-stream ingestion feeds a detection and tracking pipeline (YOLOv8 + DeepSORT); InsightFace extracts embeddings that are indexed in FAISS for similarity matching.

Re-id is a computer-vision platform for finding and tracking people across surveillance video. A React/Vite dashboard communicates with a FastAPI service, which orchestrates video ingestion, ML inference, embedding indexing, and image-search requests.

## Architecture at a glance

1. **Ingest:** Submit video with camera and location metadata through the dashboard/API.
2. **Detect and track:** YOLOv8 detects people in frames; DeepSORT maintains track identities across frames.
3. **Embed and index:** Face-quality filtering and InsightFace (ArcFace) produce 512-dimensional embeddings, stored with contextual metadata in FAISS.
4. **Search:** Upload a query image to retrieve ranked matches with similarity scores, timestamps, locations, and track IDs.
5. **Improve:** Collect match feedback for model improvement and retraining workflows.

The application consists of a **React + Vite frontend**, a **FastAPI/Uvicorn backend**, and a **PyTorch/OpenCV inference pipeline**. Runtime uploads, crops, the FAISS index, and feedback are stored under `data/`.

## Core technologies

| Component | Technology |
|---|---|
| Frontend | React 18, Vite |
| API | FastAPI, Uvicorn |
| Detection | YOLOv8, PyTorch |
| Tracking | DeepSORT |
| Face embeddings | InsightFace (ArcFace) |
| Similarity search | FAISS |
| Image processing | OpenCV |

## Setup

Prerequisites: Python 3.10+ and Node.js 18+. An NVIDIA GPU with CUDA is optional but recommended for faster inference.

```bash
git clone https://github.com/oddproblem/Re-id.git
cd Re-id
pip install -r requirements.txt
python scripts/download_models.py
```

Install and start the frontend in a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Start the API from the repository root:

```bash
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

The frontend is served at `http://localhost:5173`; API documentation is available at `http://localhost:8000/docs`. See [SETUP.md](SETUP.md) for additional setup guidance.

## Usage

Ingest a video through the dashboard or `POST /api/ingest/`, monitor processing status, then upload a query image through `POST /api/search/`. Search results include matching crops and their associated camera, location, timestamp, and track metadata. Feedback can be submitted through `POST /api/feedback/`.

## Tests

```bash
pytest ml/tests/
pytest backend/tests/
```

## Privacy and responsible use

This project is provided as-is for research and surveillance applications. Ensure compliance with applicable privacy and data-protection regulations when processing video containing individuals.
