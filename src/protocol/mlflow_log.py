"""Suivi MLflow des expériences du protocole commun.

Les calculs ont été faits sur Kaggle (results/protocol). Ce script les enregistre dans MLflow, sans rien
recalculer : un run par méthode et par graine (réglages, métriques du test et de la validation, par
catégorie), un run de synthèse (moyennes et intervalles des 3 graines, figures, rapport) et, s'il existe,
le calcul MVTec AD 2. Chaque run garde le commit, le GPU et la durée du calcul d'origine.

    pip install mlflow
    python -m src.protocol.mlflow_log                       # → mlruns/ (refait à chaque lancement)
    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db  # puis http://localhost:5000
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from src.protocol.config import REPO_ROOT

EXPERIMENT = "LightShift-PatchCore : protocole commun (MVTec AD)"
EXPERIMENT_AD2 = "LightShift-PatchCore : MVTec AD 2 (vrais éclairages)"
METRICS = ("recall", "fpr", "f1", "auroc", "ap", "precision")


def flat_params(cfg: dict, prefix: str = "") -> dict[str, str]:
    """Réglages du protocole aplatis (clé MLflow -> valeur texte, 500 caractères au plus)."""
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat_params(v, key + "."))
        else:
            out[key] = (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple)) else str(v))[:500]
    return out


def run_metrics(blocks: pd.DataFrame) -> dict[str, float]:
    """Moyennes d'une méthode et d'une graine : test et validation sous éclairage modifié, test d'origine,
    et test modifié par catégorie."""
    m = {}
    shifted = blocks[blocks.condition != "clean"]
    for role, pre in (("test", "test_"), ("validation", "val_")):
        g = shifted[shifted.role == role]
        for k in METRICS:
            if k in g and g[k].notna().any():
                m[pre + k] = float(g[k].mean())
    clean = blocks[(blocks.condition == "clean") & (blocks.role == "test")]
    for k in ("recall", "fpr", "f1", "auroc"):
        if k in clean and clean[k].notna().any():
            m["test_origine_" + k] = float(clean[k].mean())
    t = shifted[shifted.role == "test"]
    for cat, g in t.groupby("category"):
        for k in ("recall", "fpr", "f1", "auroc"):
            m[f"test_{cat}_{k}"] = float(g[k].mean())
    return m


def log_protocol(mlflow, protocol: Path) -> int:
    info = json.loads((protocol / "run_info.json").read_text(encoding="utf-8"))
    blocks = pd.read_csv(protocol / "summary" / "metrics_by_block.csv")
    study = json.loads((protocol / "summary" / "study_summary.json").read_text(encoding="utf-8"))
    cfg = info["config"]
    common_tags = {"source": "importé depuis results/protocol (calcul fait sur Kaggle, rien n'est recalculé)",
                   "git_commit": info.get("git_commit", "")[:12], "gpu": str(info.get("gpu")),
                   "torch": str(info.get("torch")), "duree_totale_minutes": str(info.get("duration_minutes"))}
    params = flat_params({k: cfg[k] for k in ("data", "splits", "shifts", "patchcore", "b1", "decision") if k in cfg})
    mlflow.set_experiment(EXPERIMENT)
    mlflow.set_experiment_tag("mlflow.experimentKind", "custom_model_development")   # vue « Model training »
    n = 0
    blocks = blocks[~blocks.method.str.startswith("Oracle")]
    for (method, seed), g in blocks.groupby(["method", "seed"]):
        with mlflow.start_run(run_name=f"{method}, graine {seed}"):
            mlflow.set_tags({**common_tags, "methode": method, "graine": str(seed),
                             "variante": str(g.variant.iloc[0]), "limite": str(g.threshold_type.iloc[0]),
                             "methode_retenue": str(method == study.get("selected_method"))})
            mlflow.log_params({**params, "graine": seed, "methode": method})
            mlflow.log_metrics(run_metrics(g))
        n += 1
    # synthèse des 3 graines
    with mlflow.start_run(run_name="Synthèse des 3 graines (test, éclairages modifiés)"):
        mlflow.set_tags({**common_tags, "methode_retenue": study.get("selected_method", ""),
                         "regle_de_choix": study.get("selection_rule", "")})
        mlflow.log_params({**params, "graines": json.dumps(study.get("seeds", []))})
        for r in study.get("test_overall", []):
            key = r["method"].replace("+", "_plus_").replace(" ", "_")
            for k in ("recall", "fpr", "f1"):
                for suffix in ("", "_ci_low", "_ci_high"):
                    v = r.get(k + suffix)
                    if v is not None:
                        mlflow.log_metric(f"{key}.{k}{suffix}", float(v))
        for f in ["summary/REPORT.md", "summary/study_summary.json", "summary/fig_recall_vs_fpr.png",
                  "summary/fig_f1_by_shift.png", "summary/fig_qr4_calibration_size.png",
                  "summary/REPRODUCTION_PATCHCORE.md", "ablations/ABLATIONS_TOUTES_CATEGORIES.md", "run_info.json"]:
            p = protocol / f
            if p.exists():
                mlflow.log_artifact(str(p), artifact_path=str(Path(f).parent) if "/" in f else None)
    return n + 1


def log_ad2(mlflow, ad2: Path) -> int:
    boot, info = ad2 / "bootstrap.csv", ad2 / "run_info.json"
    if not boot.exists():
        return 0
    b = pd.read_csv(boot)
    meta = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
    mlflow.set_experiment(EXPERIMENT_AD2)
    mlflow.set_experiment_tag("mlflow.experimentKind", "custom_model_development")
    n = 0
    for (dec, v), g in b.groupby(["decision", "variant"]):
        with mlflow.start_run(run_name=f"{v}, {dec}"):
            mlflow.set_tags({"source": "importé depuis results/mvtec_ad2", "decision": dec, "variante": v,
                             "protocole": "docs/MVTEC_AD2.md (figé avant le calcul)", "device": str(meta.get("device"))})
            mlflow.log_params({"graine": meta.get("seed"), "alpha": meta.get("alpha"),
                               "categories": json.dumps([c["category"] for c in meta.get("categories", [])])})
            for _, r in g.iterrows():
                mlflow.log_metrics({r.metric: float(r.value), f"{r.metric}_ci_low": float(r.ci_low),
                                    f"{r.metric}_ci_high": float(r.ci_high)})
        n += 1
    for f in ("RESULTATS_MVTEC_AD2.md", "metrics.csv"):
        if (ad2 / f).exists():
            with mlflow.start_run(run_name="Synthèse MVTec AD 2"):
                mlflow.log_artifact(str(ad2 / f))
            n += 1
            break
    return n


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--protocol", type=Path, default=REPO_ROOT / "results" / "protocol")
    p.add_argument("--ad2", type=Path, default=REPO_ROOT / "results" / "mvtec_ad2")
    p.add_argument("--mlruns", type=Path, default=REPO_ROOT / "mlruns")
    a = p.parse_args(argv)
    import os
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")     # pas d'envoi de statistiques d'usage
    os.environ.setdefault("DO_NOT_TRACK", "true")
    import mlflow

    if a.mlruns.exists():
        shutil.rmtree(a.mlruns)                    # tout est recopié depuis les résultats : on repart de zéro
    a.mlruns.mkdir(parents=True)
    mlflow.set_tracking_uri(f"sqlite:///{(a.mlruns / 'mlflow.db').as_posix()}")
    n = log_protocol(mlflow, a.protocol)
    n2 = log_ad2(mlflow, a.ad2)
    print(f"✓ {n} runs du protocole{f' et {n2} runs MVTec AD 2' if n2 else ''} enregistrés dans {a.mlruns}")
    print(f"  Voir : mlflow ui --backend-store-uri sqlite:///{a.mlruns.relative_to(Path.cwd()).as_posix() if a.mlruns.is_relative_to(Path.cwd()) else a.mlruns.as_posix()}/mlflow.db")


if __name__ == "__main__":
    main()
