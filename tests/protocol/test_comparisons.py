"""DUA et STFPM de bout en bout sur un faux MVTec, puis la comparaison avec l'étude (mêmes images, même analyse)."""
import pandas as pd
import pytest
import yaml

from src.protocol import comparisons, run_protocol, stfpm
from src.protocol.config import load_config
from tests.protocol.fake_mvtec import make_fake_mvtec


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cmp")
    root = make_fake_mvtec(tmp / "mvtec", n_train=24, n_test_good=8, n_test_bad=8, size=64)
    cfg = load_config(None, {
        "data.root": str(root), "data.categories": ["screw"], "data.image_size": 64,
        "splits.out_dir": str(tmp / "splits"), "splits.seeds": [42],
        "shifts.names": ["brightness"], "shifts.severities": [3],
        "patchcore.backbone": "resnet18", "patchcore.pretrained": False, "patchcore.coreset_projection_dim": 16,
        "patchcore.map_sigma": 1, "decision.alpha": 0.2, "b1.variants": [],
        "costs.latency_warmup": 1, "costs.latency_repeats": 2, "output.dir": str(tmp / "main")})
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_protocol.main(["--config", str(cfg_path), "--device", "cpu", "--variants", "instance_norm", "adabn"])
    run_protocol.main(["--config", str(cfg_path), "--device", "cpu", "--variants", "dua", "--b1-variants",
                       "--out", str(tmp / "dua")])
    stfpm.main(["--config", str(cfg_path), "--seed", "42", "--epochs", "2", "--backbone", "resnet18", "--no-pretrained",
                "--device", "cpu", "--out", str(tmp / "stfpm")])
    return tmp


def test_dua_run_has_only_vanilla_and_dua(runs):
    s = pd.read_csv(runs / "dua" / "scores.csv.gz")
    assert set(s.variant) == {"vanilla", "dua"}                       # --b1-variants vide : pas de B1


def test_stfpm_scores_follow_the_protocol_format(runs):
    s = pd.read_csv(runs / "stfpm" / "scores.csv.gz")
    main = pd.read_csv(runs / "main" / "scores.csv.gz")
    assert list(s.columns) == list(main.columns) and set(s.variant) == {"stfpm"}
    key = ["condition", "role", "image_id"]
    a = s[s.state == "adapted"][key].drop_duplicates().sort_values(key).reset_index(drop=True)
    b = main[(main.variant == "vanilla") & (main.state == "adapted")][key].drop_duplicates().sort_values(key).reset_index(drop=True)
    assert a.equals(b)                                                # exactement les mêmes images et éclairages
    assert (s[s.state == "source"].role == "calibration").all()


def test_comparison_table(runs):
    out = runs / "cmp"
    comparisons.main(["--main", str(runs / "main"), "--dua", str(runs / "dua"), "--stfpm", str(runs / "stfpm"),
                      "--alpha", "0.2", "--bootstrap", "50", "--out", str(out)])
    t = pd.read_csv(out / "bootstrap_vs_vanilla.csv")
    assert {"Vanilla", "B3", "B2-DUA", "B2-DUA+B3", "STFPM", "STFPM+B3", "B2-Instance Norm+B3"} <= set(t.method)
    md = (out / "COMPARAISONS.md").read_text(encoding="utf-8")
    assert "STFPM+B3 (modèle de nature différente)" in md and "B2-DUA+B3 (adaptation récente, CVPR 2022)" in md
