# Re-ID evaluation on human feedback labels

Generated 2026-12-10T05:53:01+00:00 by `python -m eval.evaluate_feedback`. Model: InsightFace buffalo_l (RetinaFace det_10g + ArcFace w600k_r50).

139 unique (query, result) pairs labelled Correct/Wrong on the Search page: 58 correct, 81 wrong, 4 query people. 24 crops had no detectable face on re-embedding (scored as -1).

| Metric | Value |
| --- | --- |
| Precision of the results people labelled (as shown, top-30 lists) | 41.7% |
| ROC-AUC, cosine similarity correct vs wrong | 0.758 |
| TAR @ FAR 1% / 5% / 10% | 67.2% / 69.0% / 70.7% |
| F1-optimal threshold (cosine) | 0.245 (P 97.6%, R 69.0%, F1 0.808) |
| Mean cosine: correct / wrong | 0.120 / -0.001 |
| Mean AP when labelled results are re-ranked by similarity | 0.857 |

FAR resolution is 1.2% (one wrong pair), so FAR 1% means zero false accepts.

| Query | Labelled | Correct | Precision as shown | AP re-ranked |
| --- | --- | --- | --- | --- |
| P1 | 38 | 19 | 50.0% | 0.799 |
| P2 | 38 | 12 | 31.6% | 0.887 |
| P3 | 33 | 11 | 33.3% | 0.825 |
| P4 | 30 | 16 | 53.3% | 0.917 |

Limits: 4 query people and 139 pairs from one campus deployment. Labels cover only results
that were shown and clicked, so recall over the full index is not measured here.
