"""Métriques sur cas jouets (demandé dans le sujet) : confusion, Wilson, AU-PRO, bootstrap apparié."""

import numpy as np
import pytest

from src.protocol.conformal import conformal_threshold
from src.protocol.metrics import (au_pro, auroc, confusion, oracle_f1, paired_bootstrap, pixel_auroc,
                                  wilson_interval)


def test_confusion_counts_and_rates():
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    scores = [0.1, 0.2, 0.6, 0.3, 0.9, 0.8, 0.4, 0.7]
    c = confusion(labels, scores, 0.5)
    assert (c.tp, c.fp, c.tn, c.fn) == (3, 1, 3, 1)
    assert c.recall == 0.75 and c.fpr == 0.25 and c.precision == 0.75 and c.f1 == pytest.approx(0.75)


def test_decision_is_strictly_greater():
    assert confusion([1], [0.5], 0.5).tp == 0
    assert confusion([0], [np.inf], np.inf).fp == 0          # seuil infini : jamais d'alerte


def test_wilson_known_values():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-3)


def test_auroc_and_oracle():
    y, s = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    assert auroc(y, s) == pytest.approx(0.75)
    assert oracle_f1(y, s) == pytest.approx(0.8)
    assert np.isnan(auroc([0, 0], [0.1, 0.2]))


def test_au_pro_perfect_and_random():
    rng = np.random.default_rng(0)
    masks = np.zeros((4, 32, 32), bool)
    masks[:2, 8:16, 8:16] = True
    perfect = masks.astype(float) + rng.random(masks.shape) * 0.1
    assert au_pro(masks, perfect) == pytest.approx(1.0, abs=1e-3)
    random = rng.random(masks.shape)
    assert 0.0 < au_pro(masks, random) < 0.3                  # ~0.15 attendu au hasard (FPR ≤ 0,3)
    assert pixel_auroc(masks, perfect) == pytest.approx(1.0)


def test_au_pro_weights_regions_equally():
    """Une grande région bien détectée ne compense pas une petite région manquée."""
    masks = np.zeros((1, 40, 40), bool)
    masks[0, 0:20, 0:20] = True          # grande région
    masks[0, 30:32, 30:32] = True        # petite région
    maps = np.zeros((1, 40, 40))
    maps[0, 0:20, 0:20] = 1.0            # seule la grande est détectée
    assert au_pro(masks, maps) < 0.6


def test_paired_bootstrap_identical_methods_gives_zero():
    rng = np.random.default_rng(1)
    labels = np.array([0] * 30 + [1] * 30)
    pred = rng.random(60) > 0.5
    groups = [{"labels": labels, "a": pred, "b": pred.copy()}]
    stat = lambda gs: np.mean([confusion(g["labels"], g["a"], 0.5).f1 - confusion(g["labels"], g["b"], 0.5).f1 for g in gs])
    obs, lo, hi = paired_bootstrap(groups, stat, n_boot=200)
    assert obs == lo == hi == 0.0


def test_conformal_coverage_on_simulated_scores():
    """Garantie de couverture sur données simulées échangeables : FPR moyen <= alpha."""
    rng = np.random.default_rng(0)
    for n, alpha in [(20, 0.1), (40, 0.1), (19, 0.05)]:
        fprs = [np.mean(rng.normal(size=300) > conformal_threshold(rng.normal(size=n), alpha)) for _ in range(3000)]
        assert np.mean(fprs) <= alpha + 0.005
        assert np.mean(fprs) >= alpha - 1 / (n + 1) - 0.005
