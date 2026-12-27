"""Évaluation commune de Vanilla, B3, B2 et B2+B3 (protocole EQ09).

Pour chaque graine, catégorie, condition d'éclairage et variante PatchCore, le script enregistre le
SCORE DE CHAQUE IMAGE (calibration, validation, test). Les seuils, décisions, rappel, FPR, F1 et
intervalles sont ensuite calculés par analyze_protocol.py à partir de ces scores : chaque chiffre
publié peut donc être recalculé sans relancer le GPU.

    python -m src.protocol.run_protocol                       # protocole complet
    python -m src.protocol.run_protocol --quick               # 1 graine, sévérité 3 uniquement
    python -m src.protocol.run_protocol --categories screw --seeds 42

Sorties (results/protocol/) :
    scores.csv.gz        une ligne par image × condition × variante × état (source/adapté)
    pixel_metrics.csv    AU-PRO et AUROC pixel par graine × catégorie × condition × variante × rôle
    costs.csv            temps de construction, taille de banque, latence p50/p95 par image, pic mémoire GPU
    feature_drift.csv    QR1 : dérive des statistiques de canal (moyenne, écart-type) par couche et par condition
    run_info.json        configuration, versions, appareil, empreintes des partitions
    artifacts/seed_<s>/<category>.pt   banques et calibrations pour l'application (option --artifacts)
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.protocol.config import REPO_ROOT, condition_name, conditions, load_config
from src.protocol.data import apply_geometry_mask, apply_shift_rgb, load_mask, load_rgb
from src.protocol.metrics import au_pro, pixel_auroc
from src.protocol.patchcore import ALIGNMENT, NEEDS_ADAPTATION, FeatureExtractor, build_models
from src.protocol.splits import build_split, read_split, split_fingerprint, split_path, write_split


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_partition(cfg, seed, category):
    path = split_path(cfg, seed, category)
    if path.exists():
        return read_split(path)
    rows = build_split(_abs(cfg["data"]["root"]), category, seed, cfg["splits"]["train_good"], cfg["splits"]["test"])
    write_split(rows, path)
    return rows


def _latency(model, image, warmup, repeats, device) -> dict:
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        model.score([image], with_maps=True)
    sync()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.score([image], with_maps=True)
        sync()
        times.append((time.perf_counter() - t0) * 1000)
    return {"latency_p50_ms": float(np.percentile(times, 50)), "latency_p95_ms": float(np.percentile(times, 95)),
            "latency_mean_ms": float(np.mean(times)), "latency_repeats": repeats, "latency_warmup": warmup}


def all_variants(cfg) -> list:
    """Variantes évaluées en plus de Vanilla : B2 (configs b2.variants) et B1 (configs b1.variants)."""
    return list(cfg["b2"]["variants"]) + list(cfg.get("b1", {}).get("variants", []))


def drift_rows(ref: list, cur: list, layers, base: dict) -> list:
    """QR1 : dérive moyenne des statistiques de canal d'une couche entre l'éclairage d'origine et la condition."""
    rows = []
    for layer, (m0, s0), (m1, s1) in zip(layers, ref, cur):
        mean_shift = float(((m1 - m0).abs() / (s0 + 1e-6)).mean())
        std_log_ratio = float((torch.log((s1 + 1e-6) / (s0 + 1e-6))).abs().mean())
        rows.append({**base, "layer": layer, "mean_shift": mean_shift, "std_log_ratio": std_log_ratio,
                     "drift": mean_shift + std_log_ratio})
    return rows


def run_category(cfg, seed, category, conds, variants, extractor, out_rows, pixel_rows, cost_rows,
                 artifacts_dir=None, log=print, drift_out=None):
    size = cfg["data"]["image_size"]
    part = load_partition(cfg, seed, category)
    by_role = {r: [row for row in part if row["role"] == r] for r in ("bank", "adapt", "calibration", "validation", "test")}
    load = lambda rows: [load_rgb(_abs(r["path"]), size) for r in rows]
    imgs = {role: load(rows) for role, rows in by_role.items()}
    masks = {role: np.stack([load_mask(_abs(r["mask_path"]) if r["mask_path"] else None, size) for r in by_role[role]])
             for role in ("validation", "test")}
    log(f"  [{category}] banque={len(imgs['bank'])} adaptation={len(imgs['adapt'])} calibration={len(imgs['calibration'])} "
        f"validation={len(imgs['validation'])} test={len(imgs['test'])}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    models = build_models(cfg, variants, imgs["bank"], seed, extractor=extractor)
    log(f"  [{category}] banques construites en {time.perf_counter() - t0:.0f} s")

    def emit(rows, scores, variant, state, cond, role):
        shift, sev = cond
        for r, s in zip(rows, scores):
            out_rows.append((seed, category, condition_name(shift, sev), shift or "none", sev or 0, variant, state,
                             role, r["image_id"], r["label"], r["defect_type"], float(s)))

    art = {"seed": seed, "category": category, "variants": {}, "calibration_ids": [r["image_id"] for r in by_role["calibration"]]}

    # État source : seuil « source » de Vanilla et de B2 seul, calculé sur la calibration sous éclairage d'origine.
    for v, m in models.items():
        m.adapt(None)
        s, _ = m.score(imgs["calibration"], with_maps=False)
        emit(by_role["calibration"], s, v, "source", (None, None), "calibration")
        art["variants"][v] = {"source_calibration_scores": s.tolist(), "target_calibration_scores": {}, "adabn_bn": {}}

    # Coûts : banque, construction, latence d'une image (avec échauffement et répétitions).
    cc = cfg.get("costs", {})
    for v, m in models.items():
        lat = _latency(m, imgs["test"][0], cc.get("latency_warmup", 5), cc.get("latency_repeats", 30), extractor.device)
        cost_rows.append({"seed": seed, "category": category, "variant": v, "device": str(extractor.device),
                          "bank_patches": int(m.bank.shape[0]), "bank_dim": int(m.bank.shape[1]),
                          "bank_mb": m.bank_megabytes(), "fit_seconds": m.fit_seconds, **lat})

    ref_stats = extractor.channel_stats(imgs["calibration"]) if drift_out is not None else None
    for cond in conds:
        t1 = time.perf_counter()
        shifted = {role: [apply_shift_rgb(im, *cond) for im in imgs[role]] for role in ("adapt", "calibration", "validation", "test")}
        cmasks = {role: np.stack([apply_geometry_mask(m, *cond) for m in masks[role]]) for role in ("validation", "test")}
        if drift_out is not None:
            drift_out.extend(drift_rows(ref_stats, extractor.channel_stats(shifted["calibration"]), extractor.layers,
                                        {"seed": seed, "category": category, "condition": condition_name(*cond),
                                         "shift": cond[0] or "none", "severity": cond[1] or 0}))
        for v, m in models.items():
            ta = time.perf_counter()
            m.adapt(shifted["adapt"] if v in NEEDS_ADAPTATION else None)
            adapt_s = time.perf_counter() - ta
            tc = time.perf_counter()
            s, _ = m.score(shifted["calibration"], with_maps=False)
            calib_s = time.perf_counter() - tc
            emit(by_role["calibration"], s, v, "adapted", cond, "calibration")
            art["variants"][v]["target_calibration_scores"][condition_name(*cond)] = s.tolist()
            if ALIGNMENT[v] == "adabn" and m.target_bn is not None:
                art["variants"][v]["adabn_bn"][condition_name(*cond)] = [(a.cpu(), b.cpu()) for a, b in m.target_bn]
            for role in ("validation", "test"):
                s, maps = m.score(shifted[role], with_maps=True)
                emit(by_role[role], s, v, "adapted", cond, role)
                pixel_rows.append({"seed": seed, "category": category, "condition": condition_name(*cond),
                                   "shift": cond[0] or "none", "severity": cond[1] or 0, "variant": v, "role": role,
                                   "au_pro": au_pro(cmasks[role], maps, cfg["statistics"].get("au_pro_fpr_limit", 0.3)),
                                   "pixel_auroc": pixel_auroc(cmasks[role], maps), "adapt_seconds": adapt_s,
                                   "calibration_seconds": calib_s, "n_calibration": len(shifted["calibration"])})
        log(f"  [{category}] {condition_name(*cond):22s} {time.perf_counter() - t1:5.1f} s")

    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    for row in cost_rows:
        if row["seed"] == seed and row["category"] == category:
            row["peak_gpu_mb_category"] = peak

    if artifacts_dir is not None:
        art["banks"] = {v: m.bank.detach().cpu() for v, m in models.items() if v != "coral"}
        art["source_bn"] = {v: [(a.cpu(), b.cpu()) for a, b in m.source_bn]
                            for v, m in models.items() if m.source_bn is not None}
        art["coral_sources"] = {v: {"mean": m.source_moments.mean.cpu(), "cov": m.source_moments.cov.cpu()}
                                for v, m in models.items() if m.align == "coral" and m.source_moments is not None}
        art["coral_source"] = art["coral_sources"].get("coral")            # compatibilité
        art["b1"] = cfg.get("b1", {})
        art["config"] = {"image_size": cfg["data"]["image_size"], "patchcore": cfg["patchcore"], "b2": cfg.get("b2", {}),
                         "b1": cfg.get("b1", {}), "alpha": cfg["decision"]["alpha"]}
        art["weights_fingerprint"] = extractor.weights_fingerprint
        out = Path(artifacts_dir) / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save(art, out / f"{category}.pt")
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return part


def _peak_ram_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024      # Linux : kilo-octets
    except Exception:
        return None


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "inconnu"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--data-root")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--variants", nargs="*", help="variantes B2 (Vanilla est toujours incluse)")
    ap.add_argument("--b1-variants", nargs="*", help="variantes B1 (par défaut celles de la configuration ; rien = aucune)")
    ap.add_argument("--severities", type=int, nargs="*")
    ap.add_argument("--shifts", nargs="*", help="familles de décalage (par défaut celles de la configuration), "
                                                "ex. blur perspective pour QR6")
    ap.add_argument("--quick", action="store_true", help="1 graine et sévérité 3 uniquement")
    ap.add_argument("--artifacts", action="store_true", help="sauvegarder les banques pour l'application")
    ap.add_argument("--device")
    args = ap.parse_args(argv)

    overrides = {}
    if args.data_root:
        overrides["data.root"] = args.data_root
    if args.quick:
        overrides["splits.seeds"] = [42]
        overrides["shifts.severities"] = [3]
    if args.seeds:
        overrides["splits.seeds"] = args.seeds
    if args.severities:
        overrides["shifts.severities"] = args.severities
    if args.shifts:
        overrides["shifts.names"] = args.shifts
    if args.categories:
        overrides["data.categories"] = args.categories
    if args.variants:
        overrides["b2.variants"] = args.variants
    if args.b1_variants is not None:
        overrides["b1.variants"] = args.b1_variants
    if args.out:
        overrides["output.dir"] = args.out
    cfg = load_config(args.config, overrides)

    out = _abs(cfg["output"]["dir"])
    out.mkdir(parents=True, exist_ok=True)
    conds = conditions(cfg)
    variants = all_variants(cfg)
    pc = cfg["patchcore"]
    extractor = FeatureExtractor(pc["backbone"], pc["layers"], pc.get("pretrained", True), args.device, cfg["data"]["image_size"])
    print(f"Appareil : {extractor.device} | graines {cfg['splits']['seeds']} | catégories {cfg['data']['categories']} | "
          f"{len(conds)} conditions | variantes vanilla + {variants}")

    out_rows, pixel_rows, cost_rows, drift, fingerprints = [], [], [], [], {}
    t0 = time.perf_counter()
    for seed in cfg["splits"]["seeds"]:
        print(f"\n=== graine {seed} ===")
        for cat in cfg["data"]["categories"]:
            part = run_category(cfg, seed, cat, conds, variants, extractor, out_rows, pixel_rows, cost_rows,
                                artifacts_dir=out / "artifacts" if args.artifacts else None, drift_out=drift)
            fingerprints[f"seed_{seed}/{cat}"] = split_fingerprint(part)

    cols = ["seed", "category", "condition", "shift", "severity", "variant", "state", "role", "image_id",
            "label", "defect_type", "score"]
    pd.DataFrame(out_rows, columns=cols).to_csv(out / "scores.csv.gz", index=False)
    pd.DataFrame(pixel_rows).to_csv(out / "pixel_metrics.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out / "costs.csv", index=False)
    pd.DataFrame(drift).to_csv(out / "feature_drift.csv", index=False)
    info = {"config": cfg, "conditions": [condition_name(*c) for c in conds], "split_fingerprints": fingerprints,
            "device": str(extractor.device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "python": platform.python_version(), "torch": torch.__version__,
            "timm": __import__("timm").__version__, "git_commit": _git_commit(),
            "peak_ram_mb": _peak_ram_mb(),
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
            "duration_minutes": round((time.perf_counter() - t0) / 60, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n✓ Terminé en {info['duration_minutes']} min. Scores : {out / 'scores.csv.gz'} ({len(out_rows)} lignes)")


if __name__ == "__main__":
    main()
