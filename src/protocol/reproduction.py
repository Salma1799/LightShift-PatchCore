"""GO/NO-GO 1 du sujet : PatchCore Vanilla reproduit à ± 1 point des valeurs publiées.

On mesure l'AUROC image de Vanilla sur la condition d'origine (sans changement d'éclairage), sur
validation + test réunis : ensemble, ces deux parties forment exactement le jeu de test officiel de
MVTec AD (mêmes images, même nombre). On compare à PatchCore-10 % (même taille de coreset) publié
par Roth et al., CVPR 2022, tableau S1 (AUROC image, WideResNet-50).

Différences avec l'article, à garder en tête pour lire l'écart :
- la banque n'utilise que 60 % des images normales d'entraînement (le reste sert à la calibration
  et à l'adaptation) ;
- images 256 × 256 sans recadrage central à 224.

Usage : python -m src.protocol.reproduction [--scores results/protocol/scores.csv.gz]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

# Roth et al., « Towards Total Recall in Industrial Anomaly Detection », CVPR 2022, tableau S1, PatchCore-10 %.
PUBLIE_PATCHCORE_10 = {"carpet": 0.987, "metal_nut": 1.000, "screw": 0.970, "transistor": 1.000}
TOLERANCE = 0.01  # ± 1 point, comme demandé par le sujet
NB_CATEGORIES_REQUIS = 3


def reproduction(scores: pd.DataFrame, publie: dict[str, float] = PUBLIE_PATCHCORE_10) -> pd.DataFrame:
    s = scores[(scores.condition == "clean") & (scores.variant == "vanilla")
               & scores.role.isin(["validation", "test"])]
    par_graine = (s.groupby(["category", "seed"])
                  .apply(lambda g: roc_auc_score(g.label, g.score), include_groups=False)
                  .unstack("seed"))
    images = s.groupby(["category", "seed"]).size().groupby("category").max()
    out = pd.DataFrame({
        "images": images,
        "auroc_moyenne": par_graine.mean(axis=1),
        "auroc_min": par_graine.min(axis=1),
        "auroc_max": par_graine.max(axis=1),
        "publie_patchcore_10": pd.Series(publie),
    }).dropna(subset=["auroc_moyenne"])
    out["ecart_points"] = 100 * (out.auroc_moyenne - out.publie_patchcore_10)
    out["dans_tolerance"] = out.ecart_points.abs() <= 100 * TOLERANCE
    out.index.name = "category"
    return out


def verdict(t: pd.DataFrame) -> str:
    n = int(t.dans_tolerance.sum())
    ok = n >= NB_CATEGORIES_REQUIS
    return (f"{'GO' if ok else 'NO-GO'} : {n} catégorie(s) sur {len(t)} à ± 1 point des valeurs publiées "
            f"(le sujet en demande {NB_CATEGORIES_REQUIS}).")


def markdown(t: pd.DataFrame, graines: list[int]) -> str:
    f = lambda x: f"{x:.3f}"
    lignes = [
        "# GO/NO-GO 1 : reproduction de PatchCore Vanilla (généré automatiquement)",
        "",
        "AUROC image de Vanilla, condition d'origine (sans changement d'éclairage), sur validation + test "
        "réunis, c'est-à-dire exactement le jeu de test officiel de MVTec AD. Moyenne sur les graines "
        f"{', '.join(map(str, graines))} (entre crochets : la plus basse et la plus haute). Référence : PatchCore-10 % "
        "(même taille de coreset), Roth et al., CVPR 2022, tableau S1.",
        "",
        "| Catégorie | Images | Nous | Publié | Écart (points) | ± 1 point |",
        "|---|---|---|---|---|---|",
    ]
    for c, r in t.iterrows():
        lignes.append(f"| {c} | {r.images} | {f(r.auroc_moyenne)} [{f(r.auroc_min)} ; {f(r.auroc_max)}] | "
                      f"{f(r.publie_patchcore_10)} | {r.ecart_points:+.1f} | {'oui' if r.dans_tolerance else 'non'} |")
    lignes += ["", f"**{verdict(t)}**", "",
               "Ce qui diffère de l'article : la banque n'utilise que 60 % des images normales d'entraînement "
               "(le reste sert à la calibration B3 et à l'adaptation B2), et les images sont en 256 × 256 sans "
               "recadrage à 224. Les catégories hors tolérance sont gardées telles quelles dans le tableau.", "",
               "Indice pour screw : la baseline d'origine (anomalib, banque construite sur toutes les images "
               "d'entraînement, `results/baseline_metrics.csv`) donnait 0,969, presque la valeur publiée. "
               "L'écart vient donc surtout de la banque plus petite, sur une catégorie où les vis sont "
               "orientées de façon très variable.", ""]
    return "\n".join(lignes)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scores", type=Path, default=Path("results/protocol/scores.csv.gz"))
    p.add_argument("--out", type=Path, default=Path("results/protocol/summary"))
    a = p.parse_args(argv)
    scores = pd.read_csv(a.scores)
    t = reproduction(scores)
    a.out.mkdir(parents=True, exist_ok=True)
    t.to_csv(a.out / "reproduction_patchcore.csv")
    graines = sorted(scores.seed.unique().tolist())
    (a.out / "REPRODUCTION_PATCHCORE.md").write_text(markdown(t, graines), encoding="utf-8")
    print(f"✓ {verdict(t)}  →  {a.out / 'REPRODUCTION_PATCHCORE.md'}")


if __name__ == "__main__":
    main()
