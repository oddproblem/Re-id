"""API tests with fake models: search, feedback, health and input validation."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import unit


@pytest.fixture
def client(tmp_path, monkeypatch):
    from backend.app import main
    from backend.app.api import feedback, search
    from backend.app.services import pipeline_service
    from ml.models.embeddings.faiss_index import FaissVectorStore

    store = FaissVectorStore(dimension=512)
    for m in (10, 20, 30):
        store.add(unit(m), {"camera_id": f"CAM{m}", "crop_path": f"/x/crop_{m}.jpg"})
    monkeypatch.setattr(pipeline_service, "_store", store)
    monkeypatch.setattr(search, "QUERIES_DIR", tmp_path)
    monkeypatch.setattr(feedback, "FEEDBACK_FILE", str(tmp_path / "fb.jsonl"))
    monkeypatch.setattr(feedback, "feedback_log", [])
    return TestClient(main.app), tmp_path


def _png(value: int) -> bytes:
    img = np.full((64, 64, 3), value, np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def test_health(client):
    c, _ = client
    assert c.get("/").json()["status"] == "running"


def test_search_ranks_matching_identity_first(client):
    c, tmp = client
    r = c.post("/api/search/?k=2", files={"file": ("q.png", _png(20), "image/png")})
    body = r.json()
    assert r.status_code == 200 and body["count"] == 2
    top = body["matches"][0]
    assert top["metadata"]["camera_id"] == "CAM20"
    assert top["metadata"]["crop_url"] == "/api/crops/crop_20.jpg"
    assert (tmp / "q.png").exists()  # query kept for later fine-tuning


def test_search_rejects_bad_image_and_no_face(client):
    c, _ = client
    assert c.post("/api/search/", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
    r = c.post("/api/search/", files={"file": ("b.png", _png(0), "image/png")})
    assert r.status_code == 400 and "No face" in r.json()["detail"]


def test_feedback_is_persisted_and_counted(client):
    c, tmp = client
    payload = {"result_id": 1, "query_filename": "q.png", "crop_filename": "crop_20.jpg", "is_correct": True}
    assert c.post("/api/feedback/", json=payload).json()["status"] == "recorded"
    c.post("/api/feedback/", json={**payload, "is_correct": False})
    lines = (tmp / "fb.jsonl").read_text().splitlines()
    assert [json.loads(l)["is_correct"] for l in lines] == [True, False]
    assert c.get("/api/feedback/stats").json() == {"total": 2, "correct": 1, "incorrect": 1, "accuracy": 0.5}


def test_feedback_validates_payload(client):
    c, _ = client
    assert c.post("/api/feedback/", json={"result_id": "x"}).status_code == 422
