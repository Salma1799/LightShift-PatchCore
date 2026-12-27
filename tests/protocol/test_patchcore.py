"""Variantes B2 : alignement de statistiques sur cas contrôlés (demandé dans le sujet)."""

import numpy as np
import pytest
import torch

from src.protocol.data import apply_shift_rgb
from src.protocol.patchcore import (CoralStats, FeatureExtractor, PatchCoreModel, coral_map, flatfield,
                                    greedy_coreset, patch_moments)


def test_coral_maps_target_moments_onto_source():
    g = torch.Generator().manual_seed(0)
    src = torch.randn(4000, 6, generator=g) @ torch.diag(torch.tensor([1., 2, 3, .5, 1, 4])) + 3.0
    tgt = torch.randn(4000, 6, generator=g) * 0.3 - 1.0
    mu_t, a, mu_s = coral_map(patch_moments([src]), patch_moments([tgt]), reg=1e-6)
    aligned = (tgt - mu_t) @ a + mu_s
    m = patch_moments([aligned])
    s = patch_moments([src])
    assert torch.allclose(m.mean, s.mean, atol=1e-3)
    assert torch.allclose(m.cov, s.cov, atol=0.05)


def test_patch_moments_by_chunks_equals_full():
    x = torch.randn(1000, 5)
    full = patch_moments([x])
    chunked = patch_moments([x[:300], x[300:700], x[700:]])
    assert torch.allclose(full.mean, chunked.mean, atol=1e-5) and torch.allclose(full.cov, chunked.cov, atol=1e-4)


def test_flatfield_removes_shading_gradient():
    flat = np.full((64, 64, 3), 140, np.uint8)
    shaded = apply_shift_rgb(flat, "shading", 3)
    assert shaded[:, :8].mean() < shaded[:, -8:].mean() - 40           # gradient bien présent
    corrected = flatfield(shaded)
    left, right = corrected[:, 8:16].mean(), corrected[:, -16:-8].mean()
    assert abs(left - right) < 8


def test_greedy_coreset_keeps_far_points():
    pts = torch.cat([torch.zeros(100, 2), torch.tensor([[10.0, 10.0]])])
    core = greedy_coreset(pts, ratio=0.02, proj_dim=2, seed=0)
    assert core.shape[0] == 2 and (core == torch.tensor([10.0, 10.0])).all(dim=1).any()


@pytest.fixture(scope="module")
def extractor():
    return FeatureExtractor("resnet18", ("layer2", "layer3"), pretrained=False, device="cpu", image_size=64)


def _images(n, value=120, seed=0):
    rng = np.random.default_rng(seed)
    return [np.clip(value + rng.normal(0, 8, (64, 64, 3)), 0, 255).astype(np.uint8) for _ in range(n)]


def test_adabn_source_state_restores_bank_statistics(extractor):
    m = PatchCoreModel("adabn", extractor, coreset_ratio=0.2, seed=0).fit(_images(6))
    imgs = _images(3, seed=5)
    m.adapt(None)
    s_source, _ = m.score(imgs, with_maps=False)
    m.adapt(_images(6, value=60, seed=1))                      # éclairage plus sombre
    s_dark_adapted, _ = m.score(imgs, with_maps=False)
    m.adapt(None)
    s_again, _ = m.score(imgs, with_maps=False)
    assert np.allclose(s_source, s_again) and not np.allclose(s_source, s_dark_adapted)


def test_score_shapes_and_maps(extractor):
    m = PatchCoreModel("vanilla", extractor, coreset_ratio=0.2).fit(_images(4))
    s, maps = m.score(_images(3, seed=2))
    assert s.shape == (3,) and maps.shape == (3, 64, 64) and np.all(s >= 0)


def test_dua_moves_bn_statistics_towards_target_without_touching_weights():
    import copy
    from src.protocol.patchcore import weights_fingerprint
    ex = FeatureExtractor("resnet18", ("layer2", "layer3"), pretrained=False, device="cpu", image_size=64)
    w0 = weights_fingerprint(ex.model)
    src = ex.estimate_bn(_images(6, value=100))
    bright = _images(8, value=200, seed=3)
    full = copy.deepcopy(ex).estimate_bn(bright)                 # AdaBN : tout réestimé sur la cible
    dua = ex.dua_bn(src, bright, n_aug=4)
    m_src, m_full, m_dua = src[0][0], full[0][0], dua[0][0]
    d_src, d_full = (m_dua - m_src).norm(), (m_full - m_dua).norm()
    assert d_src > 0                                              # les statistiques ont bougé vers la cible…
    assert d_full > 0 and (m_full - m_src).norm() > d_full        # … sans aller jusqu'à l'estimation complète
    assert weights_fingerprint(ex.model) == w0                    # aucun poids modifié
    assert all(b.momentum == 0.1 and not b.training for b in ex._bns())


def test_dua_variant_scores_and_restores_source_state(extractor):
    m = PatchCoreModel("dua", extractor, coreset_ratio=0.2, seed=0).fit(_images(6))
    imgs = _images(3, seed=5)
    m.adapt(None)
    s_source, _ = m.score(imgs, with_maps=False)
    m.adapt(_images(4, value=190, seed=7))
    s_adapted, _ = m.score(imgs, with_maps=False)
    m.adapt(None)
    s_back, _ = m.score(imgs, with_maps=False)
    assert s_source.shape == (3,) and not np.allclose(s_source, s_adapted)
    assert np.allclose(s_source, s_back)
