# Person Re-Identification and Tracking System

A production-grade computer vision platform for real-time person detection, tracking, and re-identification in surveillance video streams. The system combines deep learning models for detection, multi-object tracking, and facial recognition to enable rapid searching across CCTV footage archives.

## Overview

Re-id addresses the challenge of finding and tracking individuals across large volumes of surveillance video. Rather than manual frame-by-frame search, the system automatically processes video streams to extract high-fidelity facial and appearance embeddings, storing them in a searchable vector database. Users can upload a photograph and receive ranked matches from the entire ingested archive within seconds.

## Core Capabilities

- **Real-time Detection and Tracking**: YOLOv8 detects persons in video frames; DeepSORT maintains consistent identity assignments across frames despite occlusion and scene changes.
- **Face Quality Filtering**: Automatically scores facial visibility and clarity, indexing only crops with sufficient facial information for reliable matching.
- **High-Dimensional Embeddings**: InsightFace (ArcFace) extracts 512-dimensional facial embeddings optimized for person re-identification tasks.
- **Scalable Vector Search**: FAISS enables approximate nearest-neighbor search across thousands of records with sub-second latency.
- **Contextual Metadata**: Each indexed crop preserves timestamp, camera location, and track ID for investigative workflow support.
- **User Feedback Integration**: Collect correctness feedback on search results to progressively improve model performance.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Frontend (React + Vite)                      │
│                  Dashboard: Ingest Videos, Search Images             │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ HTTP/REST
                           │
┌──────────────────────────┴──────────────────────────────────────────┐
│                      FastAPI Backend (Uvicorn)                       │
│                                                                      │
│  Routes: /api/ingest  /api/search  /api/feedback  /api/retrain     │
│  Services: Pipeline orchestration, FAISS index management           │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        v                  v                  v
   ┌────────────┐   ┌────────────┐   ┌──────────────┐
   │   Video    │   │ ML Pipeline│   │ FAISS Index  │
   │  Ingestion │   │  (PyTorch) │   │  + Metadata  │
   │            │   │            │   │              │
   │ YOLOv8     │   │ - Detector │   │ 512-d vectors│
   │ DeepSORT   │   │ - Tracker  │   │ Similarities │
   │ Face Detect│   │ - ArcFace  │   │              │
   └────────────┘   └────────────┘   └──────────────┘
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
                    ┌──────v──────┐
                    │ Data Storage │
                    │              │
                    │ Crops/       │
                    │ Index/       │
                    │ Feedback     │
                    └──────────────┘
```

## Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | React 18, Vite, JavaScript | User interface for video upload and image search |
| Backend | FastAPI, Uvicorn, Python | REST API, request routing, business logic orchestration |
| Detection | YOLOv8 (PyTorch) | Person bounding box detection in video frames |
| Tracking | DeepSORT | Multi-object tracking with appearance consistency |
| Face Recognition | InsightFace (ArcFace, RetinaFace) | Facial embedding extraction and face detection |
| Search | FAISS | Approximate nearest-neighbor search on embeddings |
| ML Framework | PyTorch, OpenCV | Deep learning inference and image processing |
| Data Processing | NumPy, Pandas, scikit-learn | Numerical operations and metadata handling |

## Project Structure

```
Re-id/
│
├── backend/                          FastAPI application
│   └── app/
│       ├── main.py                   Application entry point, router configuration
│       ├── config.py                 Paths, embedding dimensions, pipeline settings
│       │
│       ├── api/
│       │   ├── ingest.py            Video ingestion and processing endpoints
│       │   ├── search.py            Image similarity search endpoint
│       │   ├── feedback.py          User feedback collection endpoint
│       │   ├── retrain.py           Model retraining trigger endpoint
│       │   └── stats.py             System statistics endpoint
│       │
│       └── services/
│           └── pipeline_service.py  ML pipeline orchestration
│
├── ml/                               Machine learning pipeline
│   ├── inference/
│   │   ├── pipeline.py              End-to-end video processing pipeline
│   │   ├── detector_inference.py    YOLOv8 person detection
│   │   ├── tracker_inference.py     DeepSORT multi-object tracking
│   │   └── reid_inference.py        ArcFace embedding extraction
│   │
│   ├── models/
│   │   ├── detector/                YOLO wrapper and utilities
│   │   ├── tracker/                 DeepSORT integration
│   │   ├── reid/                    Re-identification model definitions
│   │   └── embeddings/
│   │       └── faiss_index.py      FAISS vector store management
│   │
│   ├── training/                    Model training and fine-tuning
│   ├── config/                      YAML-based hyperparameter configs
│   ├── weights/                     Pre-trained model checkpoints (auto-downloaded)
│   └── tests/                       Unit and integration tests
│
├── frontend/                         React user interface
│   ├── src/
│   │   ├── components/              React components (forms, galleries, results)
│   │   ├── pages/                   Application pages (ingest, search)
│   │   └── api.js                   API client library
│   ├── package.json                 Node.js dependencies
│   └── vite.config.js               Build configuration
│
├── scripts/                          Automation utilities
│   ├── download_models.py           Download YOLO and face detector weights
│   ├── download_insightface_models.py  Fetch InsightFace models
│   ├── generate_test_video.py       Create synthetic test video
│   ├── verify_imports.py            Validate Python dependencies
│   └── verify_backend.py            Health check API
│
├── data/                             Runtime data (auto-created, gitignored)
│   ├── uploads/                     Ingested video files
│   ├── crops/                       Extracted person crops
│   ├── faiss_index/                 Vector index and metadata
│   └── feedback/                    User feedback for training
│
├── requirements.txt                 Python dependencies (all components)
├── SETUP.md                         Detailed installation guide
└── start.bat                        Windows startup script
```

## Installation and Setup

### Prerequisites

- Python 3.10 or higher (3.11+ recommended)
- Node.js 18 or higher with npm
- NVIDIA GPU with CUDA support (optional; CPU mode available but significantly slower)
- At least 8 GB RAM (16 GB recommended for smooth processing)

### Step 1: Clone Repository

```bash
git clone https://github.com/oddproblem/Re-id.git
cd Re-id
```

### Step 2: Install Python Dependencies

```bash
pip install -r requirements.txt
```

For GPU acceleration with PyTorch (strongly recommended):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Without this, PyTorch will run in CPU mode, resulting in significantly slower inference.

### Step 3: Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### Step 4: Download Model Weights

The system requires pre-trained weights for YOLOv8 and InsightFace models. Download these automatically:

```bash
python scripts/download_models.py
```

Models are cached locally and downloaded only once. Approximately 500 MB total disk space required.

### Step 5: Start Backend Server

Open a terminal in the project root:

```bash
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000` with interactive documentation at `http://localhost:8000/docs`.

### Step 6: Start Frontend Server

Open a second terminal:

```bash
cd frontend
npm run dev
```

The frontend will be available at `http://localhost:5173`.

### Windows Users

Run the provided batch script to launch both services simultaneously:

```bash
start.bat
```

## API Reference

### Ingest Video

**Endpoint:** `POST /api/ingest/`

Upload and process a CCTV video file. The system will detect persons, track them across frames, extract facial embeddings, and index them in FAISS.

**Request:**
- `file`: Video file (MP4, AVI, MOV)
- `camera_id`: Identifier for the camera source
- `location`: Physical location or area name

**Response:**
```json
{
  "job_id": "abc-123-def-456",
  "status": "processing",
  "camera_id": "cam_01",
  "location": "Lobby"
}
```

### Check Ingestion Progress

**Endpoint:** `GET /api/ingest/status/{job_id}`

Poll the status of an ongoing ingestion job.

**Response:**
```json
{
  "job_id": "abc-123-def-456",
  "status": "completed",
  "total_frames": 1500,
  "processed_frames": 1500,
  "persons_found": 47,
  "embeddings_indexed": 328,
  "progress_percent": 100
}
```

### List Ingestion Jobs

**Endpoint:** `GET /api/ingest/jobs`

Retrieve history of all ingestion jobs.

**Response:**
```json
{
  "jobs": [
    {
      "job_id": "abc-123-def-456",
      "status": "completed",
      "camera_id": "cam_01",
      "timestamp": "2026-04-18T10:30:00Z",
      "persons_found": 47
    }
  ]
}
```

### Search by Image

**Endpoint:** `POST /api/search/`

Upload a query image to find matching persons in the indexed database.

**Request:**
- `image`: Query image file (JPEG, PNG)
- `top_k`: Number of results to return (default: 30)
- `threshold`: Minimum similarity score (0.0 to 1.0)

**Response:**
```json
{
  "query_id": "query-789",
  "results": [
    {
      "rank": 1,
      "similarity": 0.92,
      "crop_url": "/api/crops/crop_001.jpg",
      "camera_id": "cam_01",
      "location": "Lobby",
      "timestamp": "2026-04-18T10:25:30Z",
      "track_id": "track_42"
    }
  ]
}
```

### Submit Feedback

**Endpoint:** `POST /api/feedback/`

Record user feedback on search results (correct/incorrect matches) for model improvement.

**Request:**
```json
{
  "query_id": "query-789",
  "feedback": [
    {
      "crop_id": "crop_001",
      "is_correct": true
    }
  ]
}
```

### Retrain Model

**Endpoint:** `POST /api/retrain/`

Trigger fine-tuning of the re-identification model using collected feedback.

**Response:**
```json
{
  "retrain_job_id": "retrain-001",
  "status": "started",
  "feedback_samples": 450
}
```

### System Statistics

**Endpoint:** `GET /api/stats/`

Retrieve system performance metrics and indexed data statistics.

**Response:**
```json
{
  "total_indexed_embeddings": 15000,
  "total_persons": 342,
  "faiss_index_size_mb": 245,
  "ingestion_jobs_completed": 28,
  "average_query_time_ms": 180
}
```

## Usage Workflow

### Step 1: Ingest Video

1. Open the frontend at `http://localhost:5173`
2. Navigate to the "Ingest" section
3. Select a video file from your computer
4. Enter camera identifier and location information
5. Submit the form

The system will process the video in the background. Processing time depends on video length and GPU availability.

### Step 2: Monitor Progress

The ingestion page displays real-time progress:
- Frames processed
- Persons detected
- Embeddings indexed
- Estimated time remaining

### Step 3: Search

1. Navigate to the "Search" section
2. Upload a photograph of a person you wish to locate
3. Adjust similarity threshold and result count as needed
4. Submit the search

Results appear ranked by similarity score with crop images, timestamps, and locations.

### Step 4: Provide Feedback

Click on results to mark them as correct or incorrect matches. This feedback trains the system to improve future searches.

## Performance Considerations

### GPU Acceleration

With an NVIDIA GPU (CUDA 12.8 compatible), the system achieves:
- Detection and tracking: 15-30 FPS on 1080p video
- Embedding extraction: 50-100 crops/second
- Search latency: 100-300 ms for 10,000 embeddings

CPU-only mode is approximately 5-10x slower and not recommended for production use.

### Memory Requirements

- Minimum: 8 GB RAM
- Recommended: 16 GB RAM
- VRAM: 4 GB (NVIDIA GPU)

### Storage

- FAISS index: ~16 KB per embedding (512 dimensions)
- Crop images: 50-150 KB per crop
- For 10,000 embeddings: ~200 MB index + ~500 MB crops

## Troubleshooting

### "ImportError: No module named torch"

Ensure PyTorch is installed:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### "CUDA out of memory"

Reduce batch size in `backend/app/config.py` or use CPU mode (slower but works on limited VRAM).

### "Face detection model not found"

The BlazeFace model is auto-downloaded on first run. If missing:

```bash
python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite', 'ml/weights/blaze_face_short_range.tflite')"
```

### "Port 8000 or 5173 already in use"

Specify alternative ports:

```bash
# Backend on port 8001
python -m uvicorn backend.app.main:app --reload --port 8001

# Frontend on port 5174
cd frontend && PORT=5174 npm run dev
```

### Video Processing Fails

- Ensure video format is supported (MP4, AVI, MOV recommended)
- Check available disk space in the `data/` directory
- Verify sufficient RAM (minimum 8 GB)
- Review backend logs for specific error messages

## Development and Contribution

### Project Structure Best Practices

- **Backend changes**: Modify files in `backend/app/api/` for new endpoints, `backend/app/services/` for business logic
- **ML pipeline changes**: Update `ml/inference/` for inference-time logic, `ml/training/` for model improvements
- **Frontend changes**: Edit React components in `frontend/src/`

### Running Tests

```bash
# Python backend and ML tests
pytest ml/tests/
pytest backend/tests/

# Frontend tests (if configured)
cd frontend && npm test
```

### Code Style

- Python: Follow PEP 8 conventions
- JavaScript: Use ESLint (configured in `frontend/eslint.config.js`)

### Creating a Feature Branch

```bash
git checkout -b feature/your-feature-name
# Make changes and commit
git push origin feature/your-feature-name
# Open a pull request on GitHub
```

## System Requirements Summary

| Component | Minimum | Recommended | Notes |
|-----------|---------|------------|-------|
| Python | 3.10 | 3.11+ | 3.11+ has better performance |
| RAM | 8 GB | 16 GB | Video processing is memory-intensive |
| GPU VRAM | N/A | 4 GB | NVIDIA GPU strongly recommended |
| Storage | 2 GB | 20 GB | For models, indices, and video uploads |
| GPU | N/A | NVIDIA with CUDA 12.8 | CPU-only is 5-10x slower |

## License

This project is provided as-is for research and surveillance applications. Ensure compliance with local privacy and data protection regulations when processing video containing individuals.

## Support

For issues, questions, or contributions, please open an issue on the GitHub repository or contact the development team.

---

**Built for real-world surveillance and security applications.**
