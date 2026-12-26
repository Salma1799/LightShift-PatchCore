"""Ablations du sujet sur un petit jeu factice : chaque ablation produit ses lignes, sur la validation."""

import pandas as pd
import pytest
import yaml

from src.protocol import ablations
from src.protocol.config import load_config
from tests.protocol.fake_mvtec import make_fake_mvtec


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("abl")
    root = make_fake_mvtec(tmp / "mvtec", n_train=24, n_test_good=6, n_test_bad=6, size=64)
    cfg = load_config(None, {
        "data.root": str(root), "data.categories": ["screw"], "data.image_size": 64,
        "splits.out_dir": str(tmp / "splits"), "splits.seeds": [42],
        "shifts.names": ["brightness", "shading"],
        "patchcore.backbone": "resnet18", "patchcore.pretrained": False, "patchcore.coreset_projection_dim": 16,
        "decision.alpha": 0.2, "b1.copies": 1, "b1.families": ["brightness", "shading"], "output.dir": str(tmp / "out")})
    path = tmp / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    ablations.main(["--config", str(path), "--device", "cpu"])
    return tmp / "out" / "ablations"


def test_every_ablation_is_reported(result):
    df = pd.read_csv(result / "ablations.csv")
    assert set(df.ablation) == set(ablations.ALL)
    assert set(df[df.ablation == "layers"].setting) == {"layer2", "layer3", "layer2+layer3"}
    assert set(df[df.ablation == "coreset"].setting) == {"1 %", "10 %", "25 %"}
    assert (result / "ABLATIONS.md").exists() and (result / "fig_ablations.png").exists()


def test_coreset_budget_is_equal_with_and_without_b1(result):
    df = pd.read_csv(result / "ablations.csv")
    c = df[df.ablation == "coreset"].groupby(["setting", "variant"]).bank_patches.first().unstack()
    assert (c["vanilla"] == c["b1"]).all()


def test_lofo_only_tests_the_left_out_family(result):
    df = pd.read_csv(result / "ablations.csv")
    for fam in ("brightness", "shading"):
        g = df[(df.ablation == "b1_lofo") & (df.setting == f"sans {fam}")]
        assert set(g["shift"]) == {"none", fam}
