"""
Build the fine-tuning dataset from human feedback.

Every search result a person marked Correct on the Search page links a CCTV
crop to the query person's identity. This script groups those crops (plus the
query photo itself) by identity, detects the face with the same RetinaFace
detector the app uses, and writes ArcFace-aligned 112x112 faces to

    <out>/<identity>/<n>.jpg

which is the folder-per-identity layout dataset.py expects. Wrong-labelled
results are not used as positives. Identities are written as id_001, id_002...

Usage:
    python build_dataset.py --data-dir ../data --out ../data/finetune_dataset
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _read(path: Path):
    img = cv2.imread(str(path))
    if img is None and path.name != path.name.strip():
        img = cv2.imread(str(path.with_name(path.name.strip())))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "data" / "finetune_dataset"))
    args = ap.parse_args()
    data, out = Path(args.data_dir), Path(args.out)

    from insightface.utils import face_align
    from ml.inference.face_reid import _get_app

    app = _get_app()
    groups = defaultdict(set)
    with open(data / "feedback" / "feedback.jsonl", encoding="utf-8") as f:
        labels = {}
        for line in f:
            if line.strip():
                r = json.loads(line)
                labels[(r["query_filename"], r["crop_filename"])] = r["is_correct"]
    for (q, c), ok in labels.items():
        groups[q].add(("queries", q))
        if ok:
            groups[q].add(("crops", c))

    summary = {}
    for i, (q, items) in enumerate(sorted(groups.items()), 1):
        ident = f"id_{i:03d}"
        (out / ident).mkdir(parents=True, exist_ok=True)
        n = 0
        for kind, name in sorted(items):
            path = data / ("feedback/queries" if kind == "queries" else "crops") / name
            img = _read(path)
            if img is None:
                continue
            faces = app.get(img)
            if not faces:
                continue
            face = max(faces, key=lambda f: float(f.det_score) * (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            aligned = face_align.norm_crop(img, landmark=face.kps, image_size=112)
            cv2.imwrite(str(out / ident / f"{n:03d}.jpg"), aligned)
            n += 1
        summary[ident] = n
    print(json.dumps(summary, indent=2))
    print(f"{sum(summary.values())} aligned faces across {len(summary)} identities -> {out}")


if __name__ == "__main__":
    main()
