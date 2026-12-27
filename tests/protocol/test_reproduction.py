"""GO/NO-GO 1 : AUROC Vanilla d'origine sur validation + test, comparée aux valeurs publiées."""
import pandas as pd

from src.protocol.reproduction import markdown, reproduction, verdict


def lignes(cat, seed, scores_sains, scores_defauts, role="test", condition="clean", variant="vanilla"):
    r = [{"seed": seed, "category": cat, "condition": condition, "variant": variant, "role": role,
          "label": 0, "score": s} for s in scores_sains]
    r += [{"seed": seed, "category": cat, "condition": condition, "variant": variant, "role": role,
           "label": 1, "score": s} for s in scores_defauts]
    return r


def test_reproduction_uses_validation_and_test_clean_vanilla_only():
    rows = (lignes("a", 42, [0.1, 0.2], [0.9, 0.8]) + lignes("a", 42, [0.3], [0.7], role="validation")
            + lignes("a", 42, [0.95], [0.0], role="calibration")             # calibration : ignorée
            + lignes("a", 42, [0.99], [0.0], condition="gamma_s3")           # éclairage modifié : ignoré
            + lignes("a", 42, [0.99], [0.0], variant="b1"))                  # autre méthode : ignorée
    t = reproduction(pd.DataFrame(rows), publie={"a": 0.995})
    assert t.loc["a", "images"] == 6
    assert t.loc["a", "auroc_moyenne"] == 1.0
    assert abs(t.loc["a", "ecart_points"] - 0.5) < 1e-9 and bool(t.loc["a", "dans_tolerance"])


def test_verdict_needs_three_categories_within_one_point():
    rows = []
    for cat in ("a", "b", "c"):
        rows += lignes(cat, 42, [0.1, 0.2], [0.9, 0.8])
    rows += lignes("d", 42, [0.1, 0.9], [0.2, 0.8])                          # AUROC 0,5 : hors tolérance
    t = reproduction(pd.DataFrame(rows), publie={"a": 1.0, "b": 1.0, "c": 0.995, "d": 0.98})
    assert verdict(t).startswith("GO : 3 catégorie(s) sur 4")
    assert "| d |" in markdown(t, [42]) and "non" in markdown(t, [42])
    t2 = reproduction(pd.DataFrame(rows), publie={"a": 1.0, "b": 0.9, "c": 0.9, "d": 0.98})
    assert verdict(t2).startswith("NO-GO")
