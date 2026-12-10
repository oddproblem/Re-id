import numpy as np
import pytest

from eval.metrics import (average_precision, best_threshold, cmc_rank_k,
                          mean_average_precision, roc_auc, tar_at_far)


def test_roc_auc_perfect_random_and_ties():
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert roc_auc([0.5, 0.5], [1, 0]) == 0.5
    with pytest.raises(ValueError):
        roc_auc([0.1], [1])


def test_tar_at_far_counts_allowed_false_accepts():
    scores = [0.9, 0.8, 0.7, 0.6, 0.85, 0.5, 0.4, 0.3]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    tar0, thr0 = tar_at_far(scores, labels, 0.0)   # no false accepts: must beat 0.85
    assert (tar0, thr0) == (0.25, 0.85)
    tar25, _ = tar_at_far(scores, labels, 0.25)   # one false accept allowed
    assert tar25 == 1.0


def test_best_threshold_finds_perfect_split():
    b = best_threshold([0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0])
    assert b["f1"] == 1.0 and b["threshold"] == 0.8


def test_average_precision():
    assert average_precision([1, 1, 0, 0]) == 1.0
    assert average_precision([0, 1]) == 0.5
    assert average_precision([0, 0]) == 0.0


def test_cmc_and_map():
    g = np.eye(3, dtype=np.float32)
    gids = ["a", "b", "c"]
    probes = np.array([[1, 0.1, 0], [0.2, 0, 1]], dtype=np.float32)
    assert cmc_rank_k(probes, ["a", "c"], g, gids, ks=(1,)) == {"rank1": 1.0}
    assert cmc_rank_k(probes, ["b", "c"], g, gids, ks=(1, 2))["rank2"] == 1.0
    assert mean_average_precision(probes, ["a", "c"], g, gids) == 1.0
