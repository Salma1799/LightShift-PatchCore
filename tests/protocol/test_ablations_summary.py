"""Résumé des ablations : moyenne par catégorie puis sur les catégories, B1 famille par famille."""
import pandas as pd

from src.protocol.ablations_summary import b1_by_family, load, markdown, summarize


def row(abl, setting, variant, cat, shift, auroc, condition=None):
    return {"ablation": abl, "setting": setting, "variant": variant, "seed": 42, "severity": 3,
            "bank_patches": 100, "category": cat, "condition": condition or f"{shift}_s3", "shift": shift,
            "auroc": auroc, "f1_b3": auroc, "recall_b3": auroc, "fpr_b3": 1 - auroc}


def test_summary_weights_categories_equally(tmp_path):
    rows_a = [row("coreset", "10 %", "vanilla", "a", "gamma", 0.8)] * 3 + [row("coreset", "10 %", "vanilla", "a", "none", 0.99, "clean")]
    rows_b = [row("coreset", "10 %", "vanilla", "b", "gamma", 1.0)]
    for cat, rows in (("a", rows_a), ("b", rows_b)):
        (tmp_path / cat).mkdir()
        pd.DataFrame(rows).to_csv(tmp_path / cat / "ablations.csv", index=False)
    s = summarize(load(tmp_path))
    assert len(s) == 1 and abs(s.auroc.iloc[0] - 0.9) < 1e-9       # (0,8 + 1,0) / 2, la condition d'origine exclue
    assert s.n_categories.iloc[0] == 2


def test_b1_family_deltas(tmp_path):
    rows = [row("coreset", "10 %", "vanilla", "a", "gamma", 0.80), row("coreset", "10 %", "b1", "a", "gamma", 0.90),
            row("b1_families", "gamma", "b1", "a", "gamma", 0.88), row("b1_lofo", "sans gamma", "b1", "a", "gamma", 0.84),
            row("b1_lofo", "sans gamma", "b1", "a", "shading", 0.99)]           # autre famille testée : ignorée ici
    (tmp_path / "a").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "a" / "ablations.csv", index=False)
    a = load(tmp_path)
    fam = b1_by_family(a).set_index("famille")
    assert abs(fam.loc["gamma", "delta_avec"] - 0.10) < 1e-9
    assert abs(fam.loc["gamma", "delta_sans"] - 0.04) < 1e-9
    assert "B1 famille par famille" in markdown(summarize(a), b1_by_family(a), ["a"])
