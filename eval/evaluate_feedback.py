"""
Evaluate the deployed face Re-ID model on the human Correct/Wrong labels
collected through the Search page (data/feedback/feedback.jsonl).

Each label is one (query photo, returned crop, is_correct) pair judged by a
person looking at the result. That makes it a small but real verification
set drawn from the system's own CCTV footage, unlike a public benchmark.

The script re-embeds every query and crop with the same InsightFace
buffalo_l / ArcFace w600k_r50 model the app uses, then reports:

  * precision of the results people actually labelled (system as shipped)
  * ROC-AUC of the cosine similarity for separating correct from wrong
  * TAR at fixed FAR, and the F1-optimal similarity threshold
  * per-query average precision when the labelled results are re-ranked

Query names are replaced with P1, P2, ... in the written report.

Usage:
    python -m eval.evaluate_feedback                  # writes eval/results/
    python -m eval.evaluate_feedback --data-dir data
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import average_precision, best_threshold, roc_auc, tar_at_far  # noqa: E402


def load_pairs(feedback_file: Path) -> list[dict]:
    """Unique (query, crop) pairs; if a pair was labelled twice the last label wins."""
    pairs: "OrderedDict[tuple[str, str], dict]" = OrderedDict()
    with open(feedback_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            pairs[(r["query_filename"], r["crop_filename"])] = r
    return list(pairs.values())


def _read(path: Path):
    img = cv2.imread(str(path))
    if img is None and path.name != path.name.strip():
        img = cv2.imread(str(path.with_name(path.name.strip())))
    return img


def evaluate(data_dir: Path, embed) -> dict:
    pairs = load_pairs(data_dir / "feedback" / "feedback.jsonl")
    cache: dict[str, np.ndarray | None] = {}

    def emb(path: Path):
        key = str(path)
        if key not in cache:
            img = _read(path)
            cache[key] = None if img is None else embed(img)
        return cache[key]

    alias = {q: f"P{i + 1}" for i, q in enumerate(OrderedDict.fromkeys(p["query_filename"] for p in pairs))}
    scores, labels, queries, no_face = [], [], [], 0
    for p in pairs:
        q = emb(data_dir / "feedback" / "queries" / p["query_filename"])
        c = emb(data_dir / "crops" / p["crop_filename"])
        if q is None:
            raise RuntimeError(f"no face found in query {alias[p['query_filename']]}")
        if c is None:
            no_face += 1
            s = -1.0  # the crop would never be matched: treat as the lowest score
        else:
            s = float(np.dot(q, c))
        scores.append(s)
        labels.append(bool(p["is_correct"]))
        queries.append(alias[p["query_filename"]])

    scores, labels, queries = np.array(scores), np.array(labels), np.array(queries)
    per_query = {}
    for qa in alias.values():
        m = queries == qa
        order = np.argsort(-scores[m], kind="stable")
        per_query[qa] = {
            "labelled": int(m.sum()),
            "correct": int(labels[m].sum()),
            "precision_as_shown": round(float(labels[m].mean()), 4),
            "ap_reranked": round(average_precision(labels[m][order]), 4),
        }

    tar = {}
    n_neg = int((~labels).sum())
    for far in (0.01, 0.05, 0.10):
        t, thr = tar_at_far(scores, labels, far)
        tar[f"far_{far:.2f}"] = {"tar": round(t, 4), "threshold": round(thr, 4)}

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": "InsightFace buffalo_l (RetinaFace det_10g + ArcFace w600k_r50)",
        "pairs": int(len(labels)),
        "positives": int(labels.sum()),
        "negatives": n_neg,
        "queries": len(alias),
        "crops_without_detectable_face": no_face,
        "precision_as_shown": round(float(labels.mean()), 4),
        "roc_auc": round(roc_auc(scores, labels), 4),
        "tar_at_far": tar,
        "far_resolution": round(1 / n_neg, 4),
        "best_f1_threshold": {k: round(v, 4) for k, v in best_threshold(scores, labels).items()},
        "mean_similarity": {
            "correct": round(float(scores[labels].mean()), 4),
            "wrong": round(float(scores[~labels].mean()), 4),
        },
        "per_query": per_query,
        "mean_ap_reranked": round(float(np.mean([v["ap_reranked"] for v in per_query.values()])), 4),
    }


def to_markdown(r: dict) -> str:
    t = r["tar_at_far"]
    b = r["best_f1_threshold"]
    lines = [
        "# Re-ID evaluation on human feedback labels",
        "",
        f"Generated {r['generated_utc']} by `python -m eval.evaluate_feedback`. Model: {r['model']}.",
        "",
        f"{r['pairs']} unique (query, result) pairs labelled Correct/Wrong on the Search page: "
        f"{r['positives']} correct, {r['negatives']} wrong, {r['queries']} query people. "
        f"{r['crops_without_detectable_face']} crops had no detectable face on re-embedding (scored as -1).",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Precision of the results people labelled (as shown, top-30 lists) | {r['precision_as_shown']:.1%} |",
        f"| ROC-AUC, cosine similarity correct vs wrong | {r['roc_auc']:.3f} |",
        f"| TAR @ FAR 1% / 5% / 10% | {t['far_0.01']['tar']:.1%} / {t['far_0.05']['tar']:.1%} / {t['far_0.10']['tar']:.1%} |",
        f"| F1-optimal threshold (cosine) | {b.get('threshold', float('nan')):.3f} (P {b.get('precision', 0):.1%}, R {b.get('recall', 0):.1%}, F1 {b.get('f1', 0):.3f}) |",
        f"| Mean cosine: correct / wrong | {r['mean_similarity']['correct']:.3f} / {r['mean_similarity']['wrong']:.3f} |",
        f"| Mean AP when labelled results are re-ranked by similarity | {r['mean_ap_reranked']:.3f} |",
        "",
        f"FAR resolution is {r['far_resolution']:.1%} (one wrong pair), so FAR 1% means zero false accepts.",
        "",
        "| Query | Labelled | Correct | Precision as shown | AP re-ranked |",
        "| --- | --- | --- | --- | --- |",
    ]
    for q, v in r["per_query"].items():
        lines.append(f"| {q} | {v['labelled']} | {v['correct']} | {v['precision_as_shown']:.1%} | {v['ap_reranked']:.3f} |")
    lines += [
        "",
        "Limits: 4 query people and 139 pairs from one campus deployment. Labels cover only results",
        "that were shown and clicked, so recall over the full index is not measured here.",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = ap.parse_args()

    from ml.inference.face_reid import InsightFaceExtractor

    extractor = InsightFaceExtractor()
    result = evaluate(Path(args.data_dir), extractor.extract)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "feedback_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out / "feedback_eval.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))


if __name__ == "__main__":
    main()
