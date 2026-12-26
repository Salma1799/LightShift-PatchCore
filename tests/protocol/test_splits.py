"""Partitions figées : déterminisme, absence de fuite, stratification, empreintes."""

import pytest

from src.protocol.data import list_category
from src.protocol.splits import assign_roles, build_split, check_disjoint, split_fingerprint
from tests.protocol.fake_mvtec import make_fake_mvtec

TRAIN = {"bank": 0.6, "adapt": 0.2, "calibration": 0.2}
TEST = {"validation": 0.3, "test": 0.7}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_fake_mvtec(tmp_path_factory.mktemp("mvtec"), n_train=50, n_test_good=10, n_test_bad=10, size=48)


def test_same_seed_same_partition(root):
    a = build_split(root, "screw", 42, TRAIN, TEST)
    b = build_split(root, "screw", 42, TRAIN, TEST)
    assert a == b and split_fingerprint(a) == split_fingerprint(b)


def test_different_seed_different_partition(root):
    assert split_fingerprint(build_split(root, "screw", 42, TRAIN, TEST)) != \
           split_fingerprint(build_split(root, "screw", 123, TRAIN, TEST))


def test_every_original_image_has_exactly_one_role(root):
    rows = build_split(root, "screw", 42, TRAIN, TEST)
    ids = [r["image_id"] for r in rows]
    assert len(ids) == len(set(ids)) == len(list_category(root, "screw"))


def test_roles_respect_official_splits_and_labels(root):
    rows = build_split(root, "screw", 42, TRAIN, TEST)
    for r in rows:
        if r["role"] in ("bank", "adapt", "calibration"):
            assert r["source_split"] == "train" and r["label"] == 0
        else:
            assert r["source_split"] == "test"
    counts = {role: sum(r["role"] == role for r in rows) for role in ("bank", "adapt", "calibration")}
    assert counts == {"bank": 30, "adapt": 10, "calibration": 10}


def test_test_split_is_stratified_by_defect_type(root):
    rows = build_split(root, "screw", 42, TRAIN, TEST)
    for defect in ("good", "scratch"):
        val = sum(r["role"] == "validation" and r["defect_type"] == defect for r in rows)
        assert val == 3                                  # 30 % de 10, pour chaque type


def test_leak_detection():
    rows = [{"image_id": "train/good/1.png", "role": "bank", "label": 0, "source_split": "train"},
            {"image_id": "train/good/1.png", "role": "calibration", "label": 0, "source_split": "train"}]
    with pytest.raises(AssertionError, match="Fuite"):
        check_disjoint(rows)
    with pytest.raises(AssertionError):
        check_disjoint([{"image_id": "test/good/1.png", "role": "calibration", "label": 0, "source_split": "test"}])


def test_fingerprint_detects_modified_file(root):
    rows = build_split(root, "screw", 42, TRAIN, TEST)
    tampered = [dict(r) for r in rows]
    tampered[0]["sha256"] = "0" * 64
    assert split_fingerprint(tampered) != split_fingerprint(rows)


def test_roles_do_not_depend_on_lighting(root):
    """Le découpage porte sur les images ORIGINALES : les versions éclairées héritent du rôle."""
    roles = assign_roles(list_category(root, "screw"), 42, TRAIN, TEST)
    assert all(not k.startswith("processed") for k in roles)
