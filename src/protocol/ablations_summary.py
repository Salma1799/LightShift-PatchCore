"""Résumé des ablations sur toutes les catégories disponibles.

Lit results/protocol/ablations/<catégorie>/ablations.csv (une catégorie par exécution) et écrit,
dans results/protocol/ablations/ :

    ablations_toutes_categories.csv   moyennes par ablation, réglage et variante (éclairage modifié)
    ABLATIONS_TOUTES_CATEGORIES.md    tableaux lisibles, dont B1 famille par famille

    python -m src.protocol.ablations_summary [--ablations results/protocol/ablations]

Toutes les ablations sont mesurées sur la VALIDATION (graine 42, intensité 3), jamais sur le test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

VARIANT_FR = {"vanilla": "Vanilla", "instance_norm": "B2-Instance Norm", "adabn": "B2-AdaBN",
              "coral": "B2-CORAL", "flatfield": "B2-Flat-field", "b1": "B1", "b1_coral": "B1+B2-CORAL"}
SHIFT_FR = {"brightness": "Luminosité", "contrast": "Contraste", "gamma": "Gamma",
            "color_temperature": "Temp. de couleur", "shading": "Ombrage"}


def load(root: Path) -> pd.DataFrame:
    files = sorted(root.glob("*/ablations.csv"))
    if not files:
        raise SystemExit(f"Aucun fichier ablations.csv sous {root}")
    a = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    a["group"] = np.where(a.condition == "clean", "origine", "modifié")
    a["setting"] = a.setting.astype(str).str.replace(r"n = \d+ \(toutes\)", "toutes", regex=True)
    return a


def summarize(a: pd.DataFrame) -> pd.DataFrame:
    m = a[a.group == "modifié"]
    # moyenne par catégorie d'abord, puis sur les catégories (chaque catégorie pèse autant)
    per_cat = (m.groupby(["ablation", "setting", "variant", "category"], sort=False)
                .agg(auroc=("auroc", "mean"), f1_b3=("f1_b3", "mean"), recall_b3=("recall_b3", "mean"),
                     fpr_b3=("fpr_b3", "mean"), bank_patches=("bank_patches", "mean")).reset_index())
    out = (per_cat.groupby(["ablation", "setting", "variant"], sort=False)
           .agg(auroc=("auroc", "mean"), f1_b3=("f1_b3", "mean"), recall_b3=("recall_b3", "mean"),
                fpr_b3=("fpr_b3", "mean"), bank_patches=("bank_patches", "mean"),
                n_categories=("category", "nunique")).reset_index())
    return out


def b1_by_family(a: pd.DataFrame) -> pd.DataFrame:
    m = a[a.group == "modifié"]
    van = m[(m.ablation == "coreset") & (m.setting == "10 %") & (m.variant == "vanilla")].groupby("shift").auroc.mean()
    full = m[(m.ablation == "coreset") & (m.setting == "10 %") & (m.variant == "b1")].groupby("shift").auroc.mean()
    one = m[m.ablation == "b1_families"]
    one = one[one["shift"] == one["setting"]].groupby("shift").auroc.mean()
    lofo = m[m.ablation == "b1_lofo"].copy()
    lofo = lofo[lofo["shift"] == lofo.setting.str.replace("sans ", "", regex=False)].groupby("shift").auroc.mean()
    rows = []
    for s in SHIFT_FR:
        if s in van.index:
            rows.append({"famille": s, "vanilla": van[s], "b1_5_familles": full.get(s, np.nan),
                         "b1_cette_famille": one.get(s, np.nan), "b1_sans_cette_famille": lofo.get(s, np.nan)})
    d = pd.DataFrame(rows)
    d["delta_avec"] = d.b1_5_familles - d.vanilla
    d["delta_sans"] = d.b1_sans_cette_famille - d.vanilla
    return d


def f(x, k=3):
    return "–" if pd.isna(x) else f"{x:.{k}f}"


def markdown(summary: pd.DataFrame, fam: pd.DataFrame, cats: list[str]) -> str:
    lines = ["# Ablations : résumé sur toutes les catégories (généré automatiquement)", "",
             f"Catégories : {', '.join(cats)}. Validation uniquement (graine 42, intensité 3), éclairages modifiés ; "
             "moyenne par catégorie puis sur les catégories. F1, rappel et FPR avec la limite recalibrée (B3).", ""]
    titles = {"layers": "Couches du réseau (Vanilla)", "coreset": "Taille du coreset, avec et sans B1 (même nombre de patchs)",
              "n_b2": "Nombre d'images cibles pour estimer l'alignement B2", "b1_families": "B1 avec une seule famille d'augmentation (moyenne sur les 5 familles d'éclairage testées)",
              "b1_lofo": "B1 sans une famille d'augmentation (moyenne sur les 5 familles d'éclairage testées)"}
    for abl, title in titles.items():
        d = summary[summary.ablation == abl]
        if d.empty:
            continue
        lines += [f"## {title}", "", "| Réglage | Variante | AUROC | F1 | Rappel | FPR | Patchs |", "|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            lines.append(f"| {r.setting} | {VARIANT_FR.get(r.variant, r.variant)} | {f(r.auroc)} | {f(r.f1_b3)} | "
                         f"{f(r.recall_b3)} | {f(r.fpr_b3)} | {r.bank_patches:,.0f} |".replace(",", " "))
        lines.append("")
    if not fam.empty:
        lines += ["## B1 famille par famille (AUROC sous la famille testée)", "",
                  "| Famille testée | Vanilla | B1 (5 familles) | B1 (cette famille seule) | B1 (sans cette famille) | Δ avec | Δ sans |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in fam.iterrows():
            lines.append(f"| {SHIFT_FR[r.famille]} | {f(r.vanilla)} | {f(r.b1_5_familles)} | {f(r.b1_cette_famille)} | "
                         f"{f(r.b1_sans_cette_famille)} | {f(r.delta_avec)} | {f(r.delta_sans)} |")
        lines += ["", f"Écart moyen à Vanilla : {f(fam.delta_avec.mean())} avec la famille testée dans les augmentations, "
                      f"{f(fam.delta_sans.mean())} sans.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablations", type=Path, default=Path("results/protocol/ablations"))
    args = ap.parse_args()
    a = load(args.ablations)
    summary, fam = summarize(a), b1_by_family(a)
    summary.to_csv(args.ablations / "ablations_toutes_categories.csv", index=False)
    cats = sorted(a.category.unique())
    (args.ablations / "ABLATIONS_TOUTES_CATEGORIES.md").write_text(markdown(summary, fam, cats), encoding="utf-8")
    print(f"✓ Résumé des ablations ({len(cats)} catégories) : {args.ablations / 'ABLATIONS_TOUTES_CATEGORIES.md'}")


if __name__ == "__main__":
    main()
