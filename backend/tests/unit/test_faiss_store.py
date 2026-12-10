import threading

import numpy as np

from ml.models.embeddings.faiss_index import FaissVectorStore
from tests.conftest import unit


def test_search_returns_nearest_first_with_metadata():
    store = FaissVectorStore(dimension=512)
    for i in range(5):
        store.add(unit(i), {"camera_id": f"CAM{i}"})
    res = store.search(unit(3), k=3)
    assert res[0]["id"] == 3
    assert res[0]["metadata"]["camera_id"] == "CAM3"
    assert abs(res[0]["score"] - 1.0) < 1e-5  # cosine of a vector with itself
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)


def test_empty_index_and_k_larger_than_index():
    store = FaissVectorStore(dimension=512)
    assert store.search(unit(1), k=5) == []
    store.add(unit(1), {})
    assert len(store.search(unit(1), k=50)) == 1


def test_save_load_round_trip(tmp_path):
    a = FaissVectorStore(dimension=512, persist_dir=str(tmp_path))
    a.add(unit(7), {"location": "Gate"})
    a.save()
    b = FaissVectorStore(dimension=512, persist_dir=str(tmp_path))
    assert b.load()
    assert b.size == 1
    assert b.search(unit(7), k=1)[0]["metadata"]["location"] == "Gate"


def test_rebuild_replaces_everything():
    store = FaissVectorStore(dimension=512)
    store.add(unit(1), {"v": 1})
    store.rebuild([unit(2), unit(3)], [{"v": 2}, {"v": 3}])
    assert store.size == 2
    assert store.search(unit(2), k=1)[0]["metadata"]["v"] == 2


def test_concurrent_add_and_search_keeps_metadata_aligned():
    store = FaissVectorStore(dimension=512)
    errors = []

    def writer(start):
        for i in range(start, start + 100):
            store.add(unit(i), {"i": i})

    def reader():
        for _ in range(200):
            for r in store.search(unit(5), k=3):
                if r["id"] >= store.size:
                    errors.append(r)

    threads = [threading.Thread(target=writer, args=(s,)) for s in (0, 1000)]
    threads += [threading.Thread(target=reader) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.size == 200 and not errors
    # every vector's metadata still points at the vector it was added with
    for i in (0, 57, 1099):
        assert store.search(unit(i), k=1)[0]["metadata"]["i"] == i
