"""B1 : banque invariante à l'éclairage, à budget mémoire égal à Vanilla."""

import numpy as np
import pytest

from src.protocol.b1 import FAMILIES, augment_images, random_photometric
from src.protocol.patchcore import FeatureExtractor, PatchCoreModel


def _images(n, value=120, seed=0):
    rng = np.random.default_rng(seed)
    return [np.clip(value + rng.normal(0, 8, (64, 64, 3)), 0, 255).astype(np.uint8) for _ in range(n)]


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_changes_the_image_and_stays_uint8(family):
    img = _images(1, value=150)[0]
    out = random_photometric(img, family, np.random.default_rng(3))
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.abs(out.astype(int) - img.astype(int)).mean() > 1


def test_augmentations_are_reproducible_and_sized():
    imgs = _images(3)
    a = augment_images(imgs, 2, FAMILIES, seed=7)
    b = augment_images(imgs, 2, FAMILIES, seed=7)
    assert len(a) == 6 and all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], augment_images(imgs, 2, FAMILIES, seed=8)[0])


def test_single_family_ablation_only_uses_that_family():
    img = np.full((32, 32, 3), 200, np.uint8)
    out = augment_images([img], 5, ["brightness"], seed=0)
    assert all(o.std() < 1 and o.mean() <= 200 for o in out)          # assombrissement uniforme uniquement


@pytest.fixture(scope="module")
def extractor():
    return FeatureExtractor("resnet18", ("layer2", "layer3"), pretrained=False, device="cpu", image_size=64)


def test_b1_bank_has_the_same_size_as_vanilla(extractor):
    """Budget égal : B1 voit 3 fois plus de patchs mais en garde autant que Vanilla."""
    bank = _images(6)
    van = PatchCoreModel("vanilla", extractor, coreset_ratio=0.1, seed=0).fit(bank)
    b1 = PatchCoreModel("b1", extractor, coreset_ratio=0.1, seed=0, b1_copies=2).fit(bank)
    assert b1.bank.shape == van.bank.shape
    assert b1.extra["pool_patches"] == 3 * van.extra["pool_patches"]


def test_b1_coral_adapts_with_its_own_moments(extractor):
    m = PatchCoreModel("b1_coral", extractor, coreset_ratio=0.2, seed=0, b1_copies=1).fit(_images(4))
    assert m.source_moments is not None and m.align == "coral" and m.uses_b1
    imgs = _images(2, seed=4)
    m.adapt(None)
    s0, _ = m.score(imgs, with_maps=False)
    m.adapt(_images(4, value=60, seed=1))
    s1, _ = m.score(imgs, with_maps=False)
    assert not np.allclose(s0, s1)


def test_channel_stats_detect_a_brightness_change(extractor):
    from src.protocol.run_protocol import drift_rows
    ref = extractor.channel_stats(_images(4, value=140))
    same = extractor.channel_stats(_images(4, value=140, seed=9))
    dark = extractor.channel_stats(_images(4, value=50))
    base = {"seed": 0, "category": "x", "condition": "c", "shift": "s", "severity": 3}
    d_same = sum(r["drift"] for r in drift_rows(ref, same, extractor.layers, base))
    d_dark = sum(r["drift"] for r in drift_rows(ref, dark, extractor.layers, base))
    assert d_dark > 2 * d_same
