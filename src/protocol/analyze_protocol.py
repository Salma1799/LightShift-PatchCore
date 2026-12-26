"""Analyse du protocole commun à partir des scores par image (results/protocol/scores.csv.gz).

Méthodes comparées (même modèle, mêmes images) :
    Vanilla            PatchCore, seuil conforme calculé sur la CALIBRATION sous éclairage d'origine
    B3                 PatchCore, seuil conforme recalculé sur la CALIBRATION sous l'éclairage évalué
    B2-<v>             variante B2 adaptée, seuil source (calibration sous éclairage d'origine)
    B2-<v>+B3          variante B2 adaptée, seuil conforme sous l'éclairage évalué
    Oracle (diagnostic) meilleur F1 possible en choisissant le seuil SUR le test : borne, jamais utilisable

La méthode finale est choisie sur la VALIDATION avec la règle fixée dans configs/protocol.yaml,
puis rapportée une seule fois sur le TEST.

    python -m src.protocol.analyze_protocol [--results results/protocol]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol.config import REPO_ROOT, load_config
from src.protocol.conformal import conformal_rank, conformal_threshold, min_calibration_size
from src.protocol.metrics import auroc, confusion, oracle_f1

BLOCK = ["seed", "category", "condition", "shift", "severity"]
VARIANT_LABEL = {"instance_norm": "Instance Norm", "adabn": "AdaBN", "coral": "CORAL", "flatfield": "Flat-field"}


def method_specs(variants: list[str]) -> list[dict]:
    specs = [{"method": "Vanilla", "variant": "vanilla", "threshold": "source"},
             {"method": "B3", "variant": "vanilla", "threshold": "target"}]
    for v in variants:
        specs.append({"method": f"B2-{VARIANT_LABEL.get(v, v)}", "variant": v, "threshold": "source"})
        specs.append({"method": f"B2-{VARIANT_LABEL.get(v, v)}+B3", "variant": v, "threshold": "target"})
    return specs


# ===================================================================== décisions par bloc
def compute_decisions(scores: pd.DataFrame, alpha: float, variants: list[str]):
    """-> (métriques par bloc et par méthode, décisions par image)."""
    cal = scores[scores.role == "calibration"]
    src = (cal[(cal.state == "source")].groupby(["seed", "category", "variant"]).score.apply(np.asarray))
    tgt = (cal[(cal.state == "adapted")].groupby(BLOCK + ["variant"]).score.apply(np.asarray))
    ev = scores[scores.role.isin(["validation", "test"]) & (scores.state == "adapted")]

    block_rows, image_rows = [], []
    for spec in method_specs(variants):
        sub = ev[ev.variant == spec["variant"]]
        for key, g in sub.groupby(BLOCK + ["role"]):
            seed, cat, cond, shift, sev, role = key
            cal_scores = src[(seed, cat, spec["variant"])] if spec["threshold"] == "source" else tgt[(seed, cat, cond, shift, sev, spec["variant"])]
            thr = conformal_threshold(cal_scores, alpha)
            y, s = g.label.to_numpy(), g.score.to_numpy()
            c = confusion(y, s, thr)
            block_rows.append({"method": spec["method"], "variant": spec["variant"], "threshold_type": spec["threshold"],
                               "seed": seed, "category": cat, "condition": cond, "shift": shift, "severity": sev,
                               "role": role, "threshold": thr, "n_calibration": len(cal_scores),
                               "threshold_finite": math.isfinite(thr), "auroc": auroc(y, s), **c.as_dict()})
            image_rows.append(pd.DataFrame({"method": spec["method"], "seed": seed, "category": cat, "condition": cond,
                                            "role": role, "image_id": g.image_id.to_numpy(), "defect_type": g.defect_type.to_numpy(),
                                            "label": y, "score": s, "threshold": thr, "predicted_defect": (s > thr).astype(int)}))
    # Oracle de diagnostic (Vanilla, seuil choisi sur les données évaluées)
    for key, g in ev[ev.variant == "vanilla"].groupby(BLOCK + ["role"]):
        seed, cat, cond, shift, sev, role = key
        block_rows.append({"method": "Oracle (diagnostic)", "variant": "vanilla", "threshold_type": "oracle",
                           "seed": seed, "category": cat, "condition": cond, "shift": shift, "severity": sev, "role": role,
                           "f1": oracle_f1(g.label, g.score), "auroc": auroc(g.label, g.score)})
    return pd.DataFrame(block_rows), pd.concat(image_rows, ignore_index=True)


# ===================================================================== agrégats et intervalles
def summarize(blocks: pd.DataFrame, by: list[str], metrics=("recall", "fpr", "f1", "auroc")) -> pd.DataFrame:
    """Moyenne sur les blocs pour chaque graine, puis moyenne ± écart-type entre graines."""
    per_seed = blocks.groupby(by + ["seed"])[list(metrics) + ["fn", "fp"]].mean().reset_index()
    agg = per_seed.groupby(by).agg(**{f"{m}_mean": (m, "mean") for m in metrics},
                                   **{f"{m}_std": (m, "std") for m in metrics},
                                   missed_defects_mean=("fn", "mean"), false_alarms_mean=("fp", "mean"),
                                   n_seeds=("seed", "nunique")).reset_index()
    return agg


def bootstrap_methods(images: pd.DataFrame, methods: list[str], role: str, n_boot: int, confidence: float,
                      reference: str | None = None, seed: int = 0) -> pd.DataFrame:
    """Intervalles bootstrap appariés (rééchantillonnage des images dans chaque bloc, normales et défauts
    séparément ; seuils fixés). Statistique = moyenne sur les blocs du rappel, du FPR et du F1."""
    rng = np.random.default_rng(seed)
    d = images[(images.role == role) & images.method.isin(methods)]
    blocks = list(d.groupby(["seed", "category", "condition"]))
    sums = {m: {k: np.zeros(n_boot) for k in ("recall", "fpr", "f1")} for m in methods}
    obs = {m: {k: 0.0 for k in ("recall", "fpr", "f1")} for m in methods}
    nb = 0
    for _, g in blocks:
        piv = g.pivot_table(index="image_id", columns="method", values="predicted_defect", aggfunc="first")
        if piv.shape[1] != len(methods):
            continue
        labels = g.drop_duplicates("image_id").set_index("image_id").label.reindex(piv.index).to_numpy().astype(bool)
        preds = piv[methods].to_numpy().T.astype(bool)                      # (méthodes, images)
        idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), size=(n_boot, (labels == c).sum()))
                              for c in (False, True) if (labels == c).any()], axis=1)
        yl = labels[idx]                                                    # (n_boot, n)
        for mi, m in enumerate(methods):
            p = preds[mi][idx]
            tp, fp = (p & yl).sum(1), (p & ~yl).sum(1)
            fn, tn = (~p & yl).sum(1), (~p & ~yl).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                sums[m]["recall"] += tp / (tp + fn)
                sums[m]["fpr"] += fp / (fp + tn)
                sums[m]["f1"] += np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan)
            c = confusion(labels, preds[mi].astype(float), 0.5)
            obs[m]["recall"] += c.recall
            obs[m]["fpr"] += c.fpr
            obs[m]["f1"] += c.f1
        nb += 1
    lo_q, hi_q = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100
    rows = []
    for m in methods:
        row = {"method": m, "role": role, "n_blocks": nb}
        for k in ("recall", "fpr", "f1"):
            dist = sums[m][k] / nb
            row[k] = obs[m][k] / nb
            row[f"{k}_ci_low"], row[f"{k}_ci_high"] = np.nanpercentile(dist, [lo_q, hi_q])
            if reference and m != reference:
                diff = dist - sums[reference][k] / nb
                row[f"delta_{k}_vs_{reference}"] = row[k] - obs[reference][k] / nb
                row[f"delta_{k}_ci_low"], row[f"delta_{k}_ci_high"] = np.nanpercentile(diff, [lo_q, hi_q])
        rows.append(row)
    return pd.DataFrame(rows)


def select_on_validation(blocks: pd.DataFrame, alpha: float, margin: float) -> tuple[str, pd.DataFrame]:
    """Règle fixée avant le test : F1 moyen maximal parmi les méthodes de FPR moyen <= alpha + marge,
    sur la VALIDATION et sous éclairage modifié uniquement."""
    v = blocks[(blocks.role == "validation") & (blocks.condition != "clean") & (blocks.method != "Oracle (diagnostic)")]
    table = v.groupby("method")[["f1", "fpr", "recall"]].mean().sort_values("f1", ascending=False).reset_index()
    table["admissible"] = table.fpr <= alpha + margin
    pool = table[table.admissible] if table.admissible.any() else table
    return str(pool.iloc[0].method), table


def n_curve(scores: pd.DataFrame, variant: str, method: str, alpha: float, ns: list[int], draws: int, seed: int = 0) -> pd.DataFrame:
    """QR4 : effet du nombre n d'images de calibration sur le seuil B3 (tirages sans remise)."""
    rng = np.random.default_rng(seed)
    cal = scores[(scores.role == "calibration") & (scores.state == "adapted") & (scores.variant == variant) & (scores.condition != "clean")]
    test = scores[(scores.role == "test") & (scores.state == "adapted") & (scores.variant == variant) & (scores.condition != "clean")]
    cal_g = cal.groupby(["seed", "category", "condition"]).score.apply(np.asarray)
    rows = []
    for key, g in test.groupby(["seed", "category", "condition"]):
        pool = cal_g[key]
        y, s = g.label.to_numpy(), g.score.to_numpy()
        for n in ns:
            if n > len(pool):
                continue
            for _ in range(draws):
                thr = conformal_threshold(rng.choice(pool, size=n, replace=False), alpha)
                c = confusion(y, s, thr)
                rows.append({"method": method, "n": n, "threshold_finite": math.isfinite(thr),
                             "fpr": c.fpr, "recall": c.recall, "f1": c.f1})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    return d.groupby(["method", "n"]).agg(fpr_mean=("fpr", "mean"), fpr_p90=("fpr", lambda x: np.quantile(x, 0.9)),
                                          recall_mean=("recall", "mean"), f1_mean=("f1", "mean"),
                                          finite_share=("threshold_finite", "mean"), draws=("fpr", "size")).reset_index()


def worked_example(scores: pd.DataFrame, images: pd.DataFrame, alpha: float, seed, category, condition) -> str:
    """Recalcul complet d'un exemple (seuil, TP, FP, TN, FN, rappel, F1), comme demandé par le prof."""
    cal = scores[(scores.role == "calibration") & (scores.state == "adapted") & (scores.variant == "vanilla") &
                 (scores.seed == seed) & (scores.category == category) & (scores.condition == condition)].score.sort_values().to_numpy()
    n = len(cal)
    k = conformal_rank(n, alpha)
    thr = conformal_threshold(cal, alpha)
    g = images[(images.method == "B3") & (images.role == "test") & (images.seed == seed) &
               (images.category == category) & (images.condition == condition)]
    c = confusion(g.label, g.score, thr)
    lines = [f"Exemple recalculé : B3, graine {seed}, {category}, {condition}, alpha = {alpha}", "",
             f"- {n} scores de calibration (images normales, éclairage {condition}), triés : "
             f"{', '.join(f'{x:.3f}' for x in cal[:5])} … {', '.join(f'{x:.3f}' for x in cal[-3:])}",
             f"- k = ⌈(n+1)(1−α)⌉ = ⌈{n + 1} × {1 - alpha:.2f}⌉ = {k} → seuil = {k}ᵉ plus petit score = {thr:.4f}",
             f"- Test : {c.n_normal} normales, {c.n_defect} défauts ; décision « défaut » si score > seuil",
             f"- TP = {c.tp}, FP = {c.fp}, TN = {c.tn}, FN = {c.fn}",
             f"- Rappel = TP / (TP + FN) = {c.tp}/{c.n_defect} = {c.recall:.3f}",
             f"- FPR = FP / (FP + TN) = {c.fp}/{c.n_normal} = {c.fpr:.3f}",
             f"- F1 = 2TP / (2TP + FP + FN) = {2 * c.tp}/{2 * c.tp + c.fp + c.fn} = {c.f1:.3f}"]
    return "\n".join(lines)


def _json_safe(x):
    """JSON strict : NaN / infini -> null, types numpy -> types Python."""
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ===================================================================== rapport
def _fmt(x, d=3):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def _ci(row, k):
    return f"{_fmt(row[k])} [{_fmt(row[f'{k}_ci_low'])} ; {_fmt(row[f'{k}_ci_high'])}]"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def analyze(results_dir: Path, cfg: dict) -> dict:
    out = results_dir / "summary"
    out.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(results_dir / "scores.csv.gz")
    info = json.loads((results_dir / "run_info.json").read_text(encoding="utf-8"))
    run_cfg = info.get("config", cfg)
    alpha = cfg["decision"]["alpha"]
    variants = [v for v in run_cfg["b2"]["variants"] if v in set(scores.variant)]
    st = cfg["statistics"]

    blocks, images = compute_decisions(scores, alpha, variants)
    blocks.to_csv(out / "metrics_by_block.csv", index=False)
    images.to_csv(out / "decisions_by_image.csv.gz", index=False)

    shifted = blocks[blocks.condition != "clean"]
    overall = summarize(shifted, ["method", "role"])
    by_shift = summarize(shifted, ["method", "role", "shift"])
    by_sev = summarize(shifted, ["method", "role", "shift", "severity"])
    by_cat = summarize(shifted, ["method", "role", "category"])
    clean = summarize(blocks[blocks.condition == "clean"], ["method", "role"])
    for name, df in [("overall", overall), ("by_shift", by_shift), ("by_shift_severity", by_sev),
                     ("by_category", by_cat), ("clean", clean)]:
        df.to_csv(out / f"summary_{name}.csv", index=False)

    selected, sel_table = select_on_validation(blocks, alpha, cfg["decision"].get("selection_fpr_margin", 0.05))
    sel_table.to_csv(out / "selection_validation.csv", index=False)

    core = ["Vanilla", "B3"] + [m for m in sorted(set(images.method)) if m.startswith("B2-")]
    shifted_imgs = images[images.condition != "clean"]
    boot_test = bootstrap_methods(shifted_imgs, core, "test", st["bootstrap"], st["confidence"], reference="Vanilla")
    boot_b3 = bootstrap_methods(shifted_imgs, ["B3", selected] if selected != "B3" else ["B3"], "test",
                                st["bootstrap"], st["confidence"], reference="B3")
    boot_test.to_csv(out / "bootstrap_test_vs_vanilla.csv", index=False)
    boot_b3.to_csv(out / "bootstrap_test_selected_vs_b3.csv", index=False)

    # Ombrage : défauts manqués par type de défaut
    sh = images[(images.condition.str.startswith("shading")) & (images.role == "test") & (images.label == 1)]
    shading = (sh.groupby(["method", "category", "defect_type"]).agg(defects=("label", "size"),
                                                                       missed=("predicted_defect", lambda p: int((p == 0).sum())))
               .reset_index())
    shading["recall"] = 1 - shading.missed / shading.defects
    shading.to_csv(out / "shading_missed_by_defect.csv", index=False)
    shading_sev = (sh.assign(severity=sh.condition.str.extract(r"_s(\d)$", expand=False).astype(int))
                   .groupby(["method", "severity"]).agg(defects=("label", "size"),
                                                          missed=("predicted_defect", lambda p: int((p == 0).sum())))
                   .reset_index())
    shading_sev["recall"] = 1 - shading_sev.missed / shading_sev.defects
    shading_sev.to_csv(out / "shading_missed_by_severity.csv", index=False)

    # QR4
    sel_variant = blocks[blocks.method == selected].variant.iloc[0]
    curves = [n_curve(scores, "vanilla", "B3", alpha, cfg["decision"]["n_curve"], cfg["decision"]["n_curve_draws"])]
    if selected != "B3":
        curves.append(n_curve(scores, sel_variant, selected, alpha, cfg["decision"]["n_curve"], cfg["decision"]["n_curve_draws"]))
    qr4 = pd.concat(curves, ignore_index=True)
    qr4.to_csv(out / "qr4_calibration_size.csv", index=False)

    # Pixel et coûts
    pix = pd.read_csv(results_dir / "pixel_metrics.csv")
    pix_t = pix[(pix.role == "test")]
    pixel_summary = (pix_t.assign(group=np.where(pix_t.condition == "clean", "clean", "shifted"))
                     .groupby(["variant", "group", "seed"])[["au_pro", "pixel_auroc"]].mean()
                     .groupby(["variant", "group"]).agg(au_pro_mean=("au_pro", "mean"), au_pro_std=("au_pro", "std"),
                                                         pixel_auroc_mean=("pixel_auroc", "mean")).reset_index())
    pixel_by_shift = pix_t.groupby(["variant", "shift"])[["au_pro"]].mean().reset_index()
    pixel_summary.to_csv(out / "summary_pixel.csv", index=False)
    pixel_by_shift.to_csv(out / "summary_pixel_by_shift.csv", index=False)
    costs = pd.read_csv(results_dir / "costs.csv")
    cost_summary = costs.groupby("variant")[["bank_mb", "fit_seconds", "latency_p50_ms", "latency_p95_ms"]].mean().reset_index()
    adapt_cost = pix.groupby("variant").adapt_seconds.mean().rename("adapt_seconds").reset_index()
    cost_summary = cost_summary.merge(adapt_cost, on="variant", how="left")
    cost_summary.to_csv(out / "summary_costs.csv", index=False)

    # Exemple recalculé
    ex_seed = sorted(scores.seed.unique())[0]
    ex_cat = sorted(scores.category.unique())[0]
    ex_cond = next((c for c in sorted(scores.condition.unique()) if c.startswith("color_temperature")), sorted(scores.condition.unique())[-1])
    example = worked_example(scores, images, alpha, ex_seed, ex_cat, ex_cond)

    summary = {
        "alpha": alpha, "n_min_calibration": min_calibration_size(alpha),
        "seeds": sorted(int(s) for s in scores.seed.unique()), "categories": sorted(scores.category.unique()),
        "conditions": sorted(scores.condition.unique()),
        "n_shifted_conditions": int((scores.condition.unique() != "clean").sum()), "selected_method": selected,
        "selection_rule": f"F1 moyen maximal sur la validation, parmi les méthodes de FPR moyen ≤ {alpha} + "
                          f"{cfg['decision'].get('selection_fpr_margin', 0.05)}",
        "test_overall": boot_test.round(4).to_dict(orient="records"),
        "selected_vs_b3": boot_b3.round(4).to_dict(orient="records"),
        "by_shift": by_shift[by_shift.role == "test"].round(4).to_dict(orient="records"),
        "pixel": pixel_summary.round(4).to_dict(orient="records"),
        "costs": cost_summary.round(2).to_dict(orient="records"),
        "run": {k: info.get(k) for k in ("git_commit", "device", "gpu", "torch", "duration_minutes")},
    }
    (out / "study_summary.json").write_text(json.dumps(_json_safe(summary), indent=2, ensure_ascii=False, allow_nan=False),
                                            encoding="utf-8")
    write_report(out, summary, overall, by_shift, sel_table, boot_test, boot_b3, (shading, shading_sev), qr4, pixel_summary, cost_summary,
                 clean, example, blocks)
    make_figures(out, by_shift, qr4, boot_test, selected, summary["n_shifted_conditions"])
    return summary


def write_report(out, s, overall, by_shift, sel, boot, boot_b3, shading_pair, qr4, pixel, costs, clean, example, blocks):
    shading, shading_sev = shading_pair
    t = overall[overall.role == "test"].copy()
    alpha = s["alpha"]
    lines = [
        "# Résultats du protocole commun (généré automatiquement)", "",
        f"Graines : {s['seeds']} · catégories : {', '.join(s['categories'])} · α = {alpha} "
        f"(au moins {s['n_min_calibration']} images de calibration) · commit {str(s['run'].get('git_commit'))[:8]}",
        "", "Tous les chiffres sont recalculables depuis `results/protocol/scores.csv.gz` "
        "(`python -m src.protocol.analyze_protocol`).", "",
        "## 1. Choix de la méthode, sur la validation uniquement", "",
        f"Règle fixée avant le test : {s['selection_rule']}. **Méthode retenue : {s['selected_method']}.**", "",
        _md_table(sel.assign(f1=sel.f1.map(_fmt), fpr=sel.fpr.map(_fmt), recall=sel.recall.map(_fmt))
                  .rename(columns={"method": "Méthode", "f1": "F1", "fpr": "FPR", "recall": "Rappel", "admissible": "FPR admissible"})),
        "", f"## 2. Test, éclairages modifiés ({s['n_shifted_conditions']} conditions), intervalles bootstrap appariés à 95 %", "",
        "Rappel et FPR sont présentés ensemble : une baisse des fausses alertes ne doit pas masquer des défauts manqués.", "",
        _md_table(pd.DataFrame([{"Méthode": r["method"], "Rappel": _ci(r, "recall"), "FPR": _ci(r, "fpr"), "F1": _ci(r, "f1"),
                                 "Δ F1 vs Vanilla": "–" if r["method"] == "Vanilla" else
                                 f"{_fmt(r.get('delta_f1_vs_Vanilla'))} [{_fmt(r.get('delta_f1_ci_low'))} ; {_fmt(r.get('delta_f1_ci_high'))}]"}
                                for r in boot.to_dict(orient="records")])),
        "", "Moyenne ± écart-type entre graines, avec le nombre moyen de défauts manqués et de fausses alertes par bloc :", "",
        _md_table(pd.DataFrame([{"Méthode": r.method, "Rappel": f"{_fmt(r.recall_mean)} ± {_fmt(r.recall_std)}",
                                 "FPR": f"{_fmt(r.fpr_mean)} ± {_fmt(r.fpr_std)}", "F1": f"{_fmt(r.f1_mean)} ± {_fmt(r.f1_std)}",
                                 "AUROC": _fmt(r.auroc_mean), "Défauts manqués": _fmt(r.missed_defects_mean, 1),
                                 "Fausses alertes": _fmt(r.false_alarms_mean, 1)} for r in t.itertuples()])),
        "", "## 3. Méthode retenue face à B3", "",
        _md_table(pd.DataFrame([{"Méthode": r["method"], "Rappel": _ci(r, "recall"), "FPR": _ci(r, "fpr"), "F1": _ci(r, "f1"),
                                 "Δ F1 vs B3": "–" if r["method"] == "B3" else
                                 f"{_fmt(r.get('delta_f1_vs_B3'))} [{_fmt(r.get('delta_f1_ci_low'))} ; {_fmt(r.get('delta_f1_ci_high'))}]"}
                                for r in boot_b3.to_dict(orient="records")])),
        "", "Un intervalle de différence qui contient 0 signifie que le gain n'est **pas établi**.", "",
        "## 4. Par type d'éclairage (test)", "",
        _md_table(by_shift[(by_shift.role == "test") & by_shift.method.isin(["Vanilla", "B3", s["selected_method"]])]
                  .assign(F1=lambda d: d.f1_mean.map(_fmt), Rappel=lambda d: d.recall_mean.map(_fmt),
                          FPR=lambda d: d.fpr_mean.map(_fmt), AUROC=lambda d: d.auroc_mean.map(_fmt))
                  [["method", "shift", "Rappel", "FPR", "F1", "AUROC"]].rename(columns={"method": "Méthode", "shift": "Éclairage"})),
        "", "## 5. Échecs sous ombrage : défauts manqués par type (test, sévérités 1 à 3, toutes graines)", "",
        _md_table(shading[shading.method.isin(["B3", s["selected_method"]])].sort_values(["category", "recall"])
                  .assign(recall=lambda d: d.recall.map(_fmt))
                  .rename(columns={"method": "Méthode", "category": "Catégorie", "defect_type": "Défaut", "defects": "Défauts",
                                   "missed": "Manqués", "recall": "Rappel"})),
        "", "Par intensité de l'ombrage (toutes catégories) :", "",
        _md_table(shading_sev[shading_sev.method.isin(["Vanilla", "B3", s["selected_method"]])]
                  .assign(recall=lambda d: d.recall.map(_fmt))
                  .rename(columns={"method": "Méthode", "severity": "Intensité", "defects": "Défauts",
                                   "missed": "Manqués", "recall": "Rappel"})),
        "", "## 6. QR4 : nombre d'images de calibration", "",
        f"Avec α = {alpha}, un seuil fini exige n ≥ {s['n_min_calibration']} ; en dessous, le seuil est infini et aucun défaut n'est signalé.", "",
        _md_table(qr4.assign(**{c: qr4[c].map(_fmt) for c in ["fpr_mean", "fpr_p90", "recall_mean", "f1_mean", "finite_share"]})
                  .rename(columns={"method": "Méthode", "n": "n", "fpr_mean": "FPR moyen", "fpr_p90": "FPR (90ᵉ centile)",
                                   "recall_mean": "Rappel", "f1_mean": "F1", "finite_share": "Part de seuils finis",
                                   "draws": "Tirages"})) if not qr4.empty else "(pas assez d'images de calibration)",
        "", "## 7. Localisation (AU-PRO à FPR pixel 30 %, test)", "",
        "B3 ne modifie que le seuil image : sa localisation est celle de Vanilla.", "",
        _md_table(pixel.assign(**{c: pixel[c].map(_fmt) for c in ["au_pro_mean", "au_pro_std", "pixel_auroc_mean"]})
                  .rename(columns={"variant": "Variante", "group": "Éclairage", "au_pro_mean": "AU-PRO", "au_pro_std": "écart-type",
                                   "pixel_auroc_mean": "AUROC pixel"})),
        "", "## 8. Coûts (QR5)", "",
        _md_table(costs.assign(**{c: costs[c].map(lambda x: _fmt(x, 1)) for c in costs.columns if c != "variant"})
                  .rename(columns={"variant": "Variante", "bank_mb": "Banque (Mo)", "fit_seconds": "Construction (s)",
                                   "latency_p50_ms": "Latence p50 (ms)", "latency_p95_ms": "Latence p95 (ms)",
                                   "adapt_seconds": "Adaptation B2 (s)"})),
        "", "Latence : une image, après 5 passages d'échauffement, sur 30 répétitions, sur l'appareil indiqué dans run_info.json.", "",
        "## 9. Éclairage d'origine (contrôle)", "",
        _md_table(clean[clean.role == "test"].assign(F1=lambda d: d.f1_mean.map(_fmt), FPR=lambda d: d.fpr_mean.map(_fmt),
                                                       Rappel=lambda d: d.recall_mean.map(_fmt))[["method", "Rappel", "FPR", "F1"]]
                  .rename(columns={"method": "Méthode"})),
        "", "## 10. Exemple recalculé à la main", "", example, "",
        "## Limites", "",
        "- Trois catégories d'objets (metal_nut, screw, transistor), aucune texture.",
        "- Changements d'éclairage synthétiques ; pas de validation sous éclairage réel (MVTec AD 2).",
        "- Les graines font varier à la fois le découpage et le coreset.",
        "- Les intervalles bootstrap rééchantillonnent les images de test à seuil fixé : ils n'incluent pas la variabilité de la calibration (voir QR4 pour cet effet).",
        "- Les différentes conditions d'éclairage réutilisent les mêmes images originales : elles ne sont pas indépendantes.",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figures(out, by_shift, qr4, boot, selected, n_shifted):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"Vanilla": "#C9761C", "B3": "#3567B0", selected: "#B0347A"}   # mêmes couleurs que l'interface
    # 1. Rappel vs FPR avec intervalles
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for r in boot.to_dict(orient="records"):
        c = colors.get(r["method"], "#C5CAD3")
        ax.errorbar(r["fpr"], r["recall"], xerr=[[r["fpr"] - r["fpr_ci_low"]], [r["fpr_ci_high"] - r["fpr"]]],
                    yerr=[[r["recall"] - r["recall_ci_low"]], [r["recall_ci_high"] - r["recall"]]],
                    fmt="o", color=c, ms=7, capsize=3, lw=1.2, zorder=3 if r["method"] in colors else 2)
        if r["method"] in colors:
            ax.annotate(r["method"], (r["fpr"], r["recall"]), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Taux de fausses alertes (FPR)")
    ax.set_ylabel("Rappel (défauts détectés)")
    ax.set_title(f"Test, {n_shifted} éclairages modifiés : rappel vs fausses alertes (IC 95 %)", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig_recall_vs_fpr.png", dpi=160)
    plt.close(fig)

    # 2. F1 par éclairage
    t = by_shift[(by_shift.role == "test") & by_shift.method.isin(list(colors))]
    shifts = sorted(t["shift"].unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.8 / max(1, len(colors))
    for i, m in enumerate(colors):
        d = t[t.method == m].set_index("shift").reindex(shifts)
        ax.bar(np.arange(len(shifts)) + (i - (len(colors) - 1) / 2) * w, d.f1_mean, w * 0.92, yerr=d.f1_std,
               color=colors[m], label=m, capsize=2)
    ax.set_xticks(np.arange(len(shifts)), shifts, rotation=15)
    ax.set_ylabel("F1 (moyenne sur graines)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("F1 par type d'éclairage (test, sévérités 1 à 3)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_f1_by_shift.png", dpi=160)
    plt.close(fig)

    # 3. QR4
    if not qr4.empty:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for m, g in qr4.groupby("method"):
            ax.plot(g.n, g.fpr_mean, "o-", color=colors.get(m, "#555"), label=f"{m} : FPR moyen")
            ax.plot(g.n, g.fpr_p90, "o--", color=colors.get(m, "#555"), alpha=0.6, label=f"{m} : FPR 90ᵉ centile")
        ax.set_xlabel("Images de calibration n")
        ax.set_ylabel("FPR sur le test")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        ax.set_title("QR4 : combien d'images normales cibles faut-il ?", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig_qr4_calibration_size.png", dpi=160)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--results", help="dossier des sorties de run_protocol (sinon celui de la config)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    results = Path(args.results) if args.results else Path(cfg["output"]["dir"])
    results = results if results.is_absolute() else REPO_ROOT / results
    s = analyze(results, cfg)
    print(f"✓ Méthode retenue sur la validation : {s['selected_method']}")
    print(f"✓ Rapport : {results / 'summary' / 'REPORT.md'}")


if __name__ == "__main__":
    main()
