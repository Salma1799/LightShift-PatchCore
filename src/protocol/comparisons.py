"""Comparaisons demandées par le sujet (§4.3), graine 42, sur les mêmes images que l'étude :

- une méthode d'adaptation récente de la littérature : DUA (Mirza et al., CVPR 2022), variante « dua » ;
- un modèle de nature différente : STFPM (Wang et al., BMVC 2021), variante « stfpm ».

Les scores de l'étude (graine 42), de DUA et de STFPM sont réunis, puis analysés avec les MÊMES fonctions que
l'étude (src/protocol/analyze_protocol.py) : limite conforme d'origine ou B3, moyenne sur les blocs catégorie ×
éclairage, intervalles bootstrap appariés à 95 %, écarts face à Vanilla et face à la méthode retenue.

    python -m src.protocol.comparisons [--dua results/protocol_dua] [--stfpm results/stfpm]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.protocol.analyze_protocol import bootstrap_methods, compute_decisions, summarize
from src.protocol.config import REPO_ROOT

ORDER = ["Vanilla", "B3", "B2-Instance Norm+B3", "B2-AdaBN", "B2-AdaBN+B3", "B2-DUA", "B2-DUA+B3", "STFPM", "STFPM+B3"]
NOTES = {"B2-Instance Norm+B3": "méthode retenue", "B2-DUA": "adaptation récente, CVPR 2022",
         "B2-DUA+B3": "adaptation récente, CVPR 2022", "STFPM": "modèle de nature différente",
         "STFPM+B3": "modèle de nature différente"}


def gather(main: Path, extra: list[Path], seed: int) -> tuple[pd.DataFrame, list[str]]:
    """Scores de l'étude pour la graine choisie + scores des variantes ajoutées (sans doubler Vanilla)."""
    base = pd.read_csv(main / "scores.csv.gz")
    base = base[(base.seed == seed) & base.variant.isin(["vanilla", "instance_norm", "adabn"])]
    parts, variants = [base], ["instance_norm", "adabn"]
    for d in extra:
        f = d / "scores.csv.gz"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        s = s[(s.seed == seed) & ~s.variant.isin(base.variant.unique())]
        parts.append(s)
        variants += [v for v in s.variant.unique() if v not in variants]
    return pd.concat(parts, ignore_index=True), variants


def compare(scores: pd.DataFrame, variants: list[str], alpha: float, n_boot: int, selected: str):
    blocks, images = compute_decisions(scores, alpha, variants)
    blocks = blocks[blocks.method.isin(ORDER)]
    shifted_blocks = blocks[blocks.condition != "clean"]
    test = summarize(shifted_blocks[shifted_blocks.role == "test"], ["method"])
    clean = summarize(blocks[(blocks.condition == "clean") & (blocks.role == "test")], ["method"])
    methods = [m for m in ORDER if m in set(blocks.method)]
    shifted_imgs = images[(images.condition != "clean") & images.method.isin(methods)]
    vs_van = bootstrap_methods(shifted_imgs, methods, "test", n_boot, 0.95, reference="Vanilla")
    vs_sel = bootstrap_methods(shifted_imgs, methods, "test", n_boot, 0.95, reference=selected) if selected in methods else None
    by_cat = summarize(shifted_blocks[shifted_blocks.role == "test"], ["method", "category"])
    return test, clean, vs_van, vs_sel, by_cat, methods


def _f(x, d=3):
    return "–" if x is None or pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


def _ci(r, k):
    return f"{_f(r[k])} [{_f(r[k + '_ci_low'])} ; {_f(r[k + '_ci_high'])}]"


def _d(r, k, ref):
    key = f"delta_{k}_vs_{ref}"
    if key not in r or pd.isna(r.get(key)):
        return "–"
    s = lambda x: f"{x:+.3f}".replace(".", ",").replace("-", "−")
    return f"{s(r[key])} [{s(r[f'delta_{k}_ci_low'])} ; {s(r[f'delta_{k}_ci_high'])}]"


def markdown(test, clean, vs_van, vs_sel, by_cat, methods, selected, seed, info) -> str:
    t, c = test.set_index("method"), clean.set_index("method")
    vv = vs_van.set_index("method")
    vs = vs_sel.set_index("method") if vs_sel is not None else None
    L = ["# Comparaisons demandées par le sujet (§4.3) : DUA et STFPM (généré automatiquement)", "",
         f"Graine {seed}, {by_cat.category.nunique()} catégorie(s), test sous éclairage modifié ; mêmes images, mêmes partitions et même analyse que "
         "l'étude. Intervalles bootstrap appariés à 95 %.", "",
         "- **DUA** (Mirza et al., *CVPR 2022*) : méthode d'adaptation récente de la littérature ; les statistiques BatchNorm sont "
         "mises à jour image par image sur les images d'adaptation, avec un momentum qui décroît.",
         "- **STFPM** (Wang et al., *BMVC 2021*) : modèle de nature différente (élève-professeur, ResNet-18), appris sur la banque.", "",
         "| Méthode | Rappel | Fausses alertes (FPR) | F1 | ΔF1 vs Vanilla | ΔF1 vs méthode retenue | AUROC | AUROC sous l'éclairage d'origine |",
         "|---|---|---|---|---|---|---|---|"]
    for m in methods:
        r = vv.loc[m]
        name = f"**{m}**" if m == selected else m
        note = f" ({NOTES[m]})" if m in NOTES else ""
        L.append(f"| {name}{note} | {_ci(r, 'recall')} | {_ci(r, 'fpr')} | {_ci(r, 'f1')} | {_d(r, 'f1', 'Vanilla')} | "
                 f"{_d(vs.loc[m], 'f1', selected) if vs is not None and m != selected else '–'} | "
                 f"{_f(t.auroc_mean.get(m))} | {_f(c.auroc_mean.get(m))} |")
    L += ["", "## Par catégorie (F1 / fausses alertes, test sous éclairage modifié)", "",
          "| Méthode | " + " | ".join(sorted(by_cat.category.unique())) + " |", "|---|" + "---|" * by_cat.category.nunique()]
    for m in methods:
        g = by_cat[by_cat.method == m].set_index("category")
        L.append(f"| {m} | " + " | ".join(f"{_f(g.f1_mean.get(k))} / {_f(g.fpr_mean.get(k))}" for k in sorted(by_cat.category.unique())) + " |")
    if info:
        L += ["", "## Coûts", ""] + [f"- {k} : {v}" for k, v in info.items()]
    L += ["", "Une graine seulement (les autres méthodes de l'étude en ont trois) : ces écarts sont indicatifs pour la variabilité "
          "entre graines ; les intervalles ne couvrent que le rééchantillonnage des images.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--main", type=Path, default=REPO_ROOT / "results" / "protocol")
    p.add_argument("--dua", type=Path, default=REPO_ROOT / "results" / "protocol_dua")
    p.add_argument("--stfpm", type=Path, default=REPO_ROOT / "results" / "stfpm")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "comparaisons")
    a = p.parse_args(argv)
    scores, variants = gather(a.main, [a.dua, a.stfpm], a.seed)
    summary = a.main / "summary" / "study_summary.json"
    selected = json.loads(summary.read_text(encoding="utf-8"))["selected_method"] if summary.exists() else "B2-Instance Norm+B3"
    test, clean, vs_van, vs_sel, by_cat, methods = compare(scores, variants, a.alpha, a.bootstrap, selected)
    info = {}
    for name, d in (("STFPM", a.stfpm), ("DUA", a.dua)):
        f = d / "run_info.json"
        if f.exists():
            j = json.loads(f.read_text(encoding="utf-8"))
            info[name] = f"{j.get('device')} {j.get('gpu') or ''}, {j.get('duration_minutes')} min" + (
                f", {j.get('epochs')} époques" if j.get("epochs") else "")
    a.out.mkdir(parents=True, exist_ok=True)
    test.to_csv(a.out / "comparaisons_test.csv", index=False)
    vs_van.to_csv(a.out / "bootstrap_vs_vanilla.csv", index=False)
    if vs_sel is not None:
        vs_sel.to_csv(a.out / "bootstrap_vs_methode_retenue.csv", index=False)
    by_cat.to_csv(a.out / "comparaisons_par_categorie.csv", index=False)
    (a.out / "COMPARAISONS.md").write_text(markdown(test, clean, vs_van, vs_sel, by_cat, methods, selected, a.seed, info), encoding="utf-8")
    print(f"✓ Comparaisons ({', '.join(methods)}) → {a.out / 'COMPARAISONS.md'}")


if __name__ == "__main__":
    main()
