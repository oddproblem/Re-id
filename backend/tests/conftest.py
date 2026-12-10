"""
Test setup: replace the heavy model modules (YOLO, DeepSORT, InsightFace)
with light fakes so the API and vector store can be tested on any CPU in CI.
"""

import os
import sys
import types

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, ROOT)

DIM = 512


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class FakeExtractor:
    """Returns a deterministic embedding keyed on the image's mean pixel, or None for black images."""

    def extract(self, image):
        m = int(image.mean())
        return None if m == 0 else unit(m)


class FakePipeline:
    def __init__(self, crops_dir=None, frame_skip=5, vector_store=None):
        self.extractor = FakeExtractor()
        self.vector_store = vector_store


_fake_pipeline_mod = types.ModuleType("ml.inference.pipeline")
_fake_pipeline_mod.IngestionPipeline = FakePipeline
_fake_face_mod = types.ModuleType("ml.inference.face_reid")
_fake_face_mod.InsightFaceExtractor = FakeExtractor
sys.modules.setdefault("ml.inference.pipeline", _fake_pipeline_mod)
sys.modules.setdefault("ml.inference.face_reid", _fake_face_mod)


@pytest.fixture
def unit_vec():
    return unit
