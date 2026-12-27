"""Passage complet du protocole (évaluation puis analyse) sur un petit jeu factice, et règles clés :
le choix de méthode n'utilise jamais le test ; chaque chiffre se recalcule depuis les scores."""

import json

import pandas as pd
import pytest

from src.protocol import analyze_protocol, run_protocol
from src.protocol.config import load_config
from src.protocol.conformal import conformal_threshold
from src.protocol.metrics import confusion
from tests.protocol.fake_mvtec import make_fake_mvtec


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("proto")
    root = make_fake_mvtec(tmp / "mvtec", n_train=24, n_test_good=8, n_test_bad=8, size=64)
    cfg_path = tmp / "cfg.yaml"
    cfg = load_config(None, {
        "data.root": str(root), "data.categories": ["screw"], "data.image_size": 64,
        "splits.out_dir": str(tmp / "splits"), "splits.seeds": [42, 123],
        "shifts.names": ["brightness", "shading"], "shifts.severities": [1, 3],
        "patchcore.backbone": "resnet18", "patchcore.pretrained": False, "patchcore.coreset_projection_dim": 16,
        "patchcore.map_sigma": 1, "decision.alpha": 0.2, "decision.n_curve": [3, 5], "decision.n_curve_draws": 3,
        "statistics.bootstrap": 30, "costs.latency_warmup": 1, "costs.latency_repeats": 2,
        "output.dir": str(tmp / "out")})
    import yaml
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_protocol.main(["--config", str(cfg_path), "--artifacts", "--device", "cpu"])
    analyze_protocol.main(["--config", str(cfg_path), "--results", str(tmp / "out")])
    return tmp / "out", cfg


def test_outputs_exist(run):
    out, _ = run
    for f in ["scores.csv.gz", "pixel_metrics.csv", "costs.csv", "run_info.json", "summary/REPORT.md",
              "summary/study_summary.json", "summary/decisions_by_image.csv.gz", "artifacts/seed_42/screw.pt"]:
        assert (out / f).exists(), f


def test_all_methods_share_the_same_images(run):
    out, _ = run
    d = pd.read_csv(out / "summary" / "decisions_by_image.csv.gz")
    per_method = d.groupby("method").image_id.apply(lambda s: tuple(sorted(s)))
    assert per_method.nunique() == 1


def test_vanilla_and_b3_have_identical_auroc(run):
    """Même modèle, mêmes scores : seule la limite change entre Vanilla et B3."""
    out, _ = run
    b = pd.read_csv(out / "summary" / "metrics_by_block.csv")
    v = b[b.method == "Vanilla"].set_index(["seed", "condition", "role"]).auroc
    b3 = b[b.method == "B3"].set_index(["seed", "condition", "role"]).auroc
    assert (v - b3).abs().max() == 0


def test_vanilla_threshold_never_uses_test_images(run):
    out, cfg = run
    s = pd.read_csv(out / "scores.csv.gz")
    b = pd.read_csv(out / "summary" / "metrics_by_block.csv")
    cal = s[(s.role == "calibration") & (s.state == "source") & (s.variant == "vanilla") & (s.seed == 42)].score
    expected = conformal_threshold(cal.to_numpy(), cfg["decision"]["alpha"])
    got = b[(b.method == "Vanilla") & (b.seed == 42)].threshold.unique()
    assert len(got) == 1 and got[0] == pytest.approx(expected)


def test_every_published_count_can_be_recomputed(run):
    out, _ = run
    d = pd.read_csv(out / "summary" / "decisions_by_image.csv.gz")
    b = pd.read_csv(out / "summary" / "metrics_by_block.csv")
    row = b[(b.method == "B3") & (b.role == "test")].iloc[0]
    g = d[(d.method == "B3") & (d.role == "test") & (d.seed == row.seed) & (d.condition == row.condition)]
    c = confusion(g.label, g.score, row.threshold)
    assert (c.tp, c.fp, c.tn, c.fn) == (row.tp, row.fp, row.tn, row.fn)


def test_selection_ignores_test_scores(run, tmp_path):
    """Changer tous les scores du TEST ne change pas la méthode choisie sur la validation."""
    out, cfg = run
    s = pd.read_csv(out / "scores.csv.gz")
    s.loc[s.role == "test", "score"] = 0.0
    alt = tmp_path / "alt"
    alt.mkdir()
    s.to_csv(alt / "scores.csv.gz", index=False)
    for f in ["pixel_metrics.csv", "costs.csv", "run_info.json"]:
        (alt / f).write_bytes((out / f).read_bytes())
    a = analyze_protocol.analyze(alt, cfg)["selected_method"]
    b = json.loads((out / "summary" / "study_summary.json").read_text())["selected_method"]
    assert a == b


def test_split_fingerprints_recorded(run):
    out, _ = run
    info = json.loads((out / "run_info.json").read_text())
    assert set(info["split_fingerprints"]) == {"seed_42/screw", "seed_123/screw"}



def test_app_protocol_backend_reproduces_experiment_scores(run):
    """Test d'intégration avec les vrais artefacts : l'application donne, pour la même image et le même
    éclairage, exactement le score enregistré par l'évaluation (Vanilla et méthode retenue)."""
    import cv2
    from app.models.protocol_backend import ProtocolModel
    from src.protocol.splits import read_split

    out, cfg = run
    model = ProtocolModel(out, 42, ["screw"], splits_dir=cfg["splits"]["out_dir"])
    assert model.is_ready() and model.selected
    scores = pd.read_csv(out / "scores.csv.gz")
    row = next(r for r in read_split(__import__("pathlib").Path(cfg["splits"]["out_dir"]) / "seed_42" / "screw.csv")
               if r["role"] == "test" and r["label"] == 1)
    rgb = cv2.cvtColor(cv2.imread(row["path"]), cv2.COLOR_BGR2RGB)
    variant, _ = model.lightshift
    for method, var in [("baseline", "vanilla"), ("lightshift", variant)]:
        for cond, name in [((None, None), "clean"), (("brightness", 3), "brightness_s3")]:
            expected = scores[(scores.seed == 42) & (scores.variant == var) & (scores.state == "adapted") &
                              (scores.condition == name) & (scores.image_id == row["image_id"])].score.iloc[0]
            got = model.predict(rgb, "screw", method, cond).score
            assert got == pytest.approx(expected, rel=1e-4, abs=1e-5), (method, name)


def test_app_protocol_thresholds_match_analysis(run):
    from app.models.protocol_backend import ProtocolModel

    out, cfg = run
    model = ProtocolModel(out, 42, ["screw"], splits_dir=cfg["splits"]["out_dir"])
    b = pd.read_csv(out / "summary" / "metrics_by_block.csv")
    van = b[(b.method == "Vanilla") & (b.seed == 42)].threshold.iloc[0]
    b3 = b[(b.method == "B3") & (b.seed == 42) & (b.condition == "shading_s3")].threshold.iloc[0]
    assert model.default_threshold("screw", "baseline") == pytest.approx(van)
    assert model.auto_threshold("screw", "b3", ("shading", 3)) == pytest.approx(b3)


def test_b1_methods_and_new_analyses_are_reported(run):
    out, _ = run
    summary = json.loads((out / "summary" / "study_summary.json").read_text())
    for m in ["Vanilla", "B3", "B1", "B1+B3", "B1+B2-CORAL", "B1+B2-CORAL+B3", "B2-CORAL+B3"]:
        assert m in summary["methods"], m
    for f in ["feature_drift.csv", "summary/qr1_drift_correlation.csv", "summary/qr2_ranking_vs_calibration.csv",
              "summary/exchangeability.csv", "summary/negative_results.csv"]:
        assert (out / f).exists(), f
    exch = pd.read_csv(out / "summary" / "exchangeability.csv")
    assert set(exch.calibrated_on) == {"intensité 1", "même intensité"} and set(exch.tested_on) == {"intensité 3"}
    b = pd.read_csv(out / "summary" / "metrics_by_block.csv")
    assert b.ap.notna().any() and b.fpr_at_recall90.notna().any()
    report = (out / "summary" / "REPORT.md").read_text()
    for title in ["QR1", "QR2", "Résultats défavorables", "dérive"]:
        assert title in report


def test_b1_keeps_the_same_memory_budget_as_vanilla(run):
    out, _ = run
    c = pd.read_csv(out / "costs.csv").set_index(["seed", "category", "variant"]).bank_patches
    for seed in (42, 123):
        assert c[(seed, "screw", "b1")] == c[(seed, "screw", "vanilla")] == c[(seed, "screw", "b1_coral")]


@pytest.mark.parametrize("method", ["B1+B3", "B1+B2-CORAL+B3"])
def test_app_reproduces_b1_methods(run, method):
    """L'application exécute vraiment B1 (et l'alignement CORAL sur la banque B1) : mêmes scores que l'étude."""
    import cv2
    from app.models.protocol_backend import ProtocolModel, parse_method
    from src.protocol.splits import read_split

    out, cfg = run
    model = ProtocolModel(out, 42, ["screw"], splits_dir=cfg["splits"]["out_dir"])
    model.lightshift = parse_method(method)
    variant = model.lightshift[0]
    scores = pd.read_csv(out / "scores.csv.gz")
    row = next(r for r in read_split(__import__("pathlib").Path(cfg["splits"]["out_dir"]) / "seed_42" / "screw.csv")
               if r["role"] == "test" and r["label"] == 0)
    rgb = cv2.cvtColor(cv2.imread(row["path"]), cv2.COLOR_BGR2RGB)
    for cond, name in [((None, None), "clean"), (("shading", 3), "shading_s3")]:
        expected = scores[(scores.seed == 42) & (scores.variant == variant) & (scores.state == "adapted") &
                          (scores.condition == name) & (scores.image_id == row["image_id"])].score.iloc[0]
        assert model.predict(rgb, "screw", "lightshift", cond).score == pytest.approx(expected, rel=1e-4, abs=1e-5)
        exp_thr = conformal_threshold(scores[(scores.seed == 42) & (scores.variant == variant) & (scores.role == "calibration") &
                                             (scores.state == "adapted") & (scores.condition == name)].score.to_numpy(),
                                      cfg["decision"]["alpha"])
        assert model.auto_threshold("screw", "lightshift", cond) == pytest.approx(exp_thr)


def test_verify_app_script_passes_through_the_api(run, tmp_path):
    """Le script à lancer avec les vrais modèles : photos envoyées à POST /predict, scores comparés à scores.csv.gz."""
    from src.protocol import verify_app

    out, cfg = run
    code = verify_app.main(["--data-root", cfg["data"]["root"], "--protocol-dir", str(out), "--splits", cfg["splits"]["out_dir"],
                            "--categories", "screw", "--conditions", "clean", "brightness_s3", "--n", "2",
                            "--out", str(tmp_path / "verif")])
    d = pd.read_csv(tmp_path / "verif" / "verification_app.csv")
    assert code == 0 and len(d) == 2 * 2 * 2 * 2 and d.ok.all()          # 4 photos × 2 éclairages × 2 méthodes
    assert "Vérifié" in (tmp_path / "verif" / "VERIFICATION_APP.md").read_text(encoding="utf-8")
