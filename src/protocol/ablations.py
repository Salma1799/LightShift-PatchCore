"""Ablations obligatoires du sujet (§4.5), sur les mêmes partitions que le protocole commun.

Toutes les ablations sont mesurées sur la VALIDATION (jamais sur le test), pour une graine et une intensité
d'éclairage, sur l'éclairage d'origine et sur les 5 familles d'éclairage :

    layers       couches du réseau : layer2 seule, layer3 seule, layer2 + layer3 (Vanilla et B3)
    coreset      taille du coreset 1 %, 10 %, 25 %, avec et sans B1, à budget mémoire égal
    n_b2         nombre n d'images cibles pour B2 (AdaBN, CORAL) : 1, 5, 10, 20, toutes
    b1_families  B1 avec une seule famille d'augmentation à la fois
    b1_lofo      B1 sans la famille d'éclairage testée (leave-one-family-out) : B1 aide-t-il sur un
                 éclairage qu'il n'a jamais vu ?

    python -m src.protocol.ablations [--only layers coreset] [--seed 42] [--severity 3]

Sorties (results/protocol/ablations/) : ablations.csv (une ligne par réglage × catégorie × condition),
ablations_summary.csv, ABLATIONS.md et fig_ablations.png.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.protocol.b1 import FAMILIES
from src.protocol.config import REPO_ROOT, condition_name, load_config
from src.protocol.conformal import conformal_threshold
from src.protocol.data import apply_shift_rgb, load_rgb
from src.protocol.metrics import auroc, average_precision, confusion
from src.protocol.patchcore import ALIGNMENT, FeatureExtractor, PatchCoreModel, model_kwargs
from src.protocol.run_protocol import _abs, load_partition

ALL = ("layers", "coreset", "n_b2", "b1_families", "b1_lofo")


def _metrics(y, s, thr_source, thr_target) -> dict:
    cs, ct = confusion(y, s, thr_source), confusion(y, s, thr_target)
    return {"auroc": auroc(y, s), "ap": average_precision(y, s),
            "recall_source": cs.recall, "fpr_source": cs.fpr, "f1_source": cs.f1,
            "recall_b3": ct.recall, "fpr_b3": ct.fpr, "f1_b3": ct.f1}


class Bench:
    """Images d'une catégorie (une graine) et évaluation d'un modèle sur la validation."""

    def __init__(self, cfg, seed, category, severity, alpha, log=print):
        size = cfg["data"]["image_size"]
        part = load_partition(cfg, seed, category)
        rows = {r: [x for x in part if x["role"] == r] for r in ("bank", "adapt", "calibration", "validation")}
        self.imgs = {r: [load_rgb(_abs(x["path"]), size) for x in v] for r, v in rows.items()}
        self.labels = np.array([x["label"] for x in rows["validation"]])
        self.conds = [(None, None)] + [(f, severity) for f in cfg["shifts"]["names"]]
        self.shifted = {c: {r: [apply_shift_rgb(im, *c) for im in self.imgs[r]] for r in ("adapt", "calibration", "validation")}
                        for c in self.conds}
        self.seed, self.category, self.alpha = seed, category, alpha
        log(f"  [{category}] banque={len(self.imgs['bank'])} adaptation={len(self.imgs['adapt'])} "
            f"calibration={len(self.imgs['calibration'])} validation={len(self.imgs['validation'])}")

    def evaluate(self, model, conds=None, n_adapt=None, rng=None) -> list[dict]:
        model.adapt(None)
        src_cal, _ = model.score(self.imgs["calibration"], with_maps=False)
        thr_source = conformal_threshold(src_cal, self.alpha)
        rows = []
        for c in conds or self.conds:
            sh = self.shifted[c]
            if model.align in ("adabn", "coral"):
                adapt = sh["adapt"]
                if n_adapt is not None and n_adapt < len(adapt):
                    adapt = [adapt[i] for i in rng.choice(len(adapt), size=n_adapt, replace=False)]
                model.adapt(adapt)
            cal, _ = model.score(sh["calibration"], with_maps=False)
            s, _ = model.score(sh["validation"], with_maps=False)
            rows.append({"category": self.category, "condition": condition_name(*c), "shift": c[0] or "none",
                         **_metrics(self.labels, s, thr_source, conformal_threshold(cal, self.alpha))})
        return rows


def _model(cfg, extractor, variant, seed, **over):
    kw = model_kwargs(cfg, seed)
    kw.update(over)
    ex = copy.deepcopy(extractor) if ALIGNMENT[variant] == "adabn" else extractor
    return PatchCoreModel(variant, ex, **kw)


def run(cfg, seed, severity, categories, only, device, log=print) -> pd.DataFrame:
    pc = cfg["patchcore"]
    alpha = cfg["decision"]["alpha"]
    rows = []
    base_ex = FeatureExtractor(pc["backbone"], pc["layers"], pc.get("pretrained", True), device, cfg["data"]["image_size"])
    families = tuple(cfg.get("b1", {}).get("families", FAMILIES))

    def add(ablation, setting, variant, model, results, t0):
        for r in results:
            rows.append({"ablation": ablation, "setting": setting, "variant": variant, "seed": seed, "severity": severity,
                         "bank_patches": int(model.bank.shape[0]), "bank_dim": int(model.bank.shape[1]),
                         "fit_seconds": model.fit_seconds, "elapsed_seconds": time.perf_counter() - t0, **r})

    for cat in categories:
        bench = Bench(cfg, seed, cat, severity, alpha, log)
        bank = bench.imgs["bank"]

        if "layers" in only:
            for layers in (["layer2"], ["layer3"], ["layer2", "layer3"]):
                t0 = time.perf_counter()
                ex = base_ex if list(layers) == list(pc["layers"]) else FeatureExtractor(
                    pc["backbone"], layers, pc.get("pretrained", True), device, cfg["data"]["image_size"])
                m = _model(cfg, ex, "vanilla", seed).fit(bank)
                add("layers", "+".join(layers), "vanilla", m, bench.evaluate(m), t0)
                log(f"  [{cat}] couches {'+'.join(layers)} : {time.perf_counter() - t0:.0f} s")
                del m, ex

        if "coreset" in only:
            for ratio in (0.01, 0.10, 0.25):
                for variant in ("vanilla", "b1"):
                    t0 = time.perf_counter()
                    m = _model(cfg, base_ex, variant, seed, coreset_ratio=ratio).fit(bank)
                    add("coreset", f"{int(round(ratio * 100))} %", variant, m, bench.evaluate(m), t0)
                    log(f"  [{cat}] coreset {ratio:.0%} {variant} : {time.perf_counter() - t0:.0f} s")
                    del m

        if "n_b2" in only:
            for variant in ("adabn", "coral"):
                t0 = time.perf_counter()
                m = _model(cfg, base_ex, variant, seed).fit(bank)
                n_all = len(bench.imgs["adapt"])
                for n in sorted({1, 5, 10, 20, n_all}):
                    if n > n_all:
                        continue
                    rng = np.random.default_rng(seed + n)
                    add("n_b2", f"n = {n}" if n < n_all else f"n = {n} (toutes)", variant, m,
                        bench.evaluate(m, n_adapt=n, rng=rng), t0)
                log(f"  [{cat}] n pour B2 {variant} : {time.perf_counter() - t0:.0f} s")
                del m

        if "b1_families" in only:
            for fam in families:
                t0 = time.perf_counter()
                m = _model(cfg, base_ex, "b1", seed, b1_families=(fam,)).fit(bank)
                add("b1_families", fam, "b1", m, bench.evaluate(m), t0)
                log(f"  [{cat}] B1 famille {fam} : {time.perf_counter() - t0:.0f} s")
                del m

        if "b1_lofo" in only:
            for fam in families:
                t0 = time.perf_counter()
                m = _model(cfg, base_ex, "b1", seed, b1_families=tuple(f for f in families if f != fam)).fit(bank)
                conds = [(None, None)] + [c for c in bench.conds if c[0] == fam]
                add("b1_lofo", f"sans {fam}", "b1", m, bench.evaluate(m, conds=conds), t0)
                log(f"  [{cat}] B1 sans {fam} : {time.perf_counter() - t0:.0f} s")
                del m

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Moyenne sur les catégories, séparément pour l'éclairage d'origine et les éclairages modifiés."""
    d = df.assign(lighting=np.where(df.condition == "clean", "origine", "modifié"))
    cols = ["auroc", "ap", "recall_source", "fpr_source", "f1_source", "recall_b3", "fpr_b3", "f1_b3",
            "bank_patches", "fit_seconds"]
    return d.groupby(["ablation", "setting", "variant", "lighting"], sort=False)[cols].mean().reset_index()


TITLES = {
    "layers": "Couches du réseau (Vanilla ; « B3 » = même modèle, limite recalibrée)",
    "coreset": "Taille du coreset, avec et sans B1 (même nombre de patchs gardés pour B1 et Vanilla)",
    "n_b2": "Nombre n d'images cibles pour l'alignement B2 (limite B3 calculée sur toute la calibration)",
    "b1_families": "B1 avec une seule famille d'augmentation",
    "b1_lofo": "B1 sans la famille d'éclairage testée (éclairage jamais vu par B1)",
}


def write_report(out: Path, df: pd.DataFrame, summary: pd.DataFrame, meta: dict) -> None:
    f = lambda x: "–" if pd.isna(x) else f"{x:.3f}"
    lines = ["# Ablations (générées automatiquement)", "",
             f"Graine {meta['seed']}, intensité d'éclairage {meta['severity']}, catégories : {', '.join(meta['categories'])}. "
             "Mesures sur la **validation** uniquement : ces réglages ne sont jamais choisis sur le test.", "",
             "« origine » = éclairage d'origine ; « modifié » = moyenne sur les familles d'éclairage évaluées. "
             "« F1 source » = limite apprise sous l'éclairage d'origine ; « F1 B3 » = limite recalibrée sous l'éclairage évalué.", ""]
    for ab, title in TITLES.items():
        g = summary[summary.ablation == ab]
        if g.empty:
            continue
        lines += [f"## {title}", "",
                  "| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.setting} | {r.variant} | {r.lighting} | {f(r.auroc)} | {f(r.ap)} | {f(r.f1_source)} | "
                         f"{f(r.fpr_source)} | {f(r.f1_b3)} | {f(r.fpr_b3)} | {f(r.recall_b3)} | {int(r.bank_patches)} |")
        lines.append("")
    lofo = df[df.ablation == "b1_lofo"]
    if not lofo.empty:
        lines += ["## Lecture de « B1 sans la famille testée »", "",
                  "Pour chaque famille, la ligne « modifié » ne porte que sur cette famille, que B1 n'a pas vue. "
                  "À comparer avec Vanilla (ablation coreset, 10 %) : si B1 n'aide que sur les familles qu'il a vues, "
                  "son gain vient de la ressemblance entre les augmentations et le test, pas d'une vraie invariance.", ""]
    (out / "ABLATIONS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_figure(out: Path, summary: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(ab, summary[(summary.ablation == ab) & (summary.lighting == "modifié")]) for ab in ("layers", "coreset", "n_b2")]
    panels = [(ab, g) for ab, g in panels if not g.empty]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8), squeeze=False)
    colors = {"vanilla": "#C9761C", "b1": "#B0347A", "adabn": "#3567B0", "coral": "#2E7D4F"}
    for ax, (ab, g) in zip(axes[0], panels):
        settings = list(dict.fromkeys(g.setting))
        variants = list(dict.fromkeys(g.variant))
        w = 0.8 / len(variants)
        for i, v in enumerate(variants):
            d = g[g.variant == v].set_index("setting").reindex(settings)
            ax.bar(np.arange(len(settings)) + (i - (len(variants) - 1) / 2) * w, d.auroc, w * 0.92,
                   color=colors.get(v, "#777"), label=v)
        ax.set_xticks(np.arange(len(settings)), settings, rotation=15, fontsize=8)
        ax.set_ylim(max(0.0, float(g.auroc.min()) - 0.1), 1.0)
        ax.set_ylabel("AUROC (validation, éclairage modifié)")
        ax.set_title(ab, fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_ablations.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--data-root")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--only", nargs="*", choices=ALL)
    ap.add_argument("--device")
    args = ap.parse_args(argv)
    overrides = {"data.root": args.data_root} if args.data_root else {}
    cfg = load_config(args.config, overrides)
    categories = args.categories or cfg["data"]["categories"]
    out = Path(args.out) if args.out else _abs(cfg["output"]["dir"]) / "ablations"
    out.mkdir(parents=True, exist_ok=True)
    only = tuple(args.only or ALL)
    t0 = time.perf_counter()
    df = run(cfg, args.seed, args.severity, categories, only, args.device)
    df.to_csv(out / "ablations.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "ablations_summary.csv", index=False)
    meta = {"seed": args.seed, "severity": args.severity, "categories": categories, "ablations": list(only),
            "duration_minutes": round((time.perf_counter() - t0) / 60, 1)}
    (out / "ablations_info.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out, df, summary, meta)
    make_figure(out, summary)
    print(f"\n✓ Ablations terminées en {meta['duration_minutes']} min : {out / 'ABLATIONS.md'}")


if __name__ == "__main__":
    main()
