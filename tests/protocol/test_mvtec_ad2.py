"""MVTec AD 2 : lecture de l'éclairage, décisions (limite d'origine, B3 sur les autres éclairages), exécution complète."""
import cv2
import numpy as np
import pandas as pd
import pytest

from src.protocol import mvtec_ad2 as ad2

LIGHTS = ("regular", "overexposed", "underexposed", "shift_1")


def test_lighting_from_file_name():
    assert ad2.lighting("003_overexposed.png") == "overexposed"
    assert ad2.lighting("x/012_shift_2.png") == "shift_2"
    with pytest.raises(ValueError):
        ad2.lighting("003.png")


def _scores():
    rows = [{"category": "c", "variant": "vanilla", "role": "calibration", "image_id": f"v{i}", "lighting": "regular",
             "label": 0, "score": float(i)} for i in range(10)]                    # limite d'origine = 9
    for li, light in enumerate(LIGHTS):
        for i in range(5):
            rows.append({"category": "c", "variant": "vanilla", "role": "test", "image_id": f"{light}/g{i}",
                         "lighting": light, "label": 0, "score": 10.0 + li})        # saines : 10, 11, 12, 13
        rows.append({"category": "c", "variant": "vanilla", "role": "test", "image_id": f"{light}/b",
                     "lighting": light, "label": 1, "score": 50.0})
    return pd.DataFrame(rows)


def test_decisions_original_threshold_and_other_lightings():
    d = ad2.decisions(_scores(), alpha=0.10)
    o = d[d.decision == "origine"]
    assert set(o.threshold) == {9.0} and o[o.label == 0].pred.all()              # toutes les saines en fausse alerte
    b = d[d.decision == "b3_autres"]
    assert "regular" not in set(b.lighting)                                       # pas de B3 sous l'éclairage régulier
    thr = b.groupby("lighting").threshold.first()
    assert thr["overexposed"] == 13.0                                            # max des 10 saines des AUTRES éclairages modifiés
    assert thr["shift_1"] == 12.0
    m = ad2.metrics_table(d)
    tot = m[(m.decision == "origine") & (m.lighting == "tous modifiés")].iloc[0]
    assert tot.fpr == 1.0 and tot.recall == 1.0 and tot.normales == 15


def _fake_ad2(root, cat="sheet_metal", n_good=5, n_bad=2, size=48):
    rng = np.random.default_rng(0)
    base = root / "archive" / cat
    def img(path, bright=0, defect=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        x = np.clip(rng.normal(120 + bright, 10, (size, size * 2, 3)), 0, 255).astype(np.uint8)
        if defect:
            x[10:20, 10:30] = 255
        cv2.imwrite(str(path), x)
    for i in range(6):
        img(base / "train" / "good" / f"{i:03d}_regular.png")
    for i in range(10):
        img(base / "validation" / "good" / f"{i:03d}_regular.png")
    for li, light in enumerate(LIGHTS):
        for i in range(n_good):
            img(base / "test_public" / "good" / f"{i:03d}_{light}.png", bright=15 * li)
        for i in range(n_bad):
            img(base / "test_public" / "bad" / f"{i:03d}_{light}.png", bright=15 * li, defect=True)
            m = np.zeros((size, size * 2), np.uint8); m[10:20, 10:30] = 255
            mp = base / "test_public" / "ground_truth" / "bad" / f"{i:03d}_{light}_mask.png"
            mp.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(mp), m)
    return root


def test_end_to_end_on_fake_ad2(tmp_path):
    root = _fake_ad2(tmp_path / "data")
    out = tmp_path / "out"
    ad2.main(["--data-root", str(root), "--categories", "sheet_metal", "--out", str(out), "--bootstrap", "50",
              "--override", "patchcore.backbone=resnet18", "patchcore.pretrained=false", "data.image_size=64",
              "patchcore.coreset_projection_dim=16"])
    s = pd.read_csv(out / "scores.csv.gz")
    assert set(s.variant) == set(ad2.VARIANTS)
    assert (s[s.role == "test"].groupby("variant").size() == 4 * (5 + 2)).all()
    boot = pd.read_csv(out / "bootstrap.csv")
    assert set(boot.decision) == {"origine", "b3_autres"} and boot.value.notna().all()
    assert pd.read_csv(out / "pixel_metrics.csv").au_pro.between(0, 1).all()
    md = (out / "RESULTATS_MVTEC_AD2.md").read_text(encoding="utf-8")
    assert "B3, autres éclairages" in md and "| sheet_metal | overexposed | Vanilla |" in md
