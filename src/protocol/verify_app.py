"""Vérifie, avec les VRAIS modèles, que l'application donne les mêmes scores que l'expérience.

Des photos du test passent par l'API (POST /predict, comme dans l'interface), avec les artefacts de
la graine 42 ; leurs scores sont comparés à ceux de results/protocol/scores.csv.gz calculés sur
Kaggle pour les mêmes images, la même méthode et le même éclairage.

    baseline    -> variante vanilla
    lightshift  -> variante de la méthode retenue sur la validation (study_summary.json ; B2-Instance Norm)

Les deux calculs n'ont pas été faits sur le même matériel (GPU T4 sur Kaggle, souvent CPU en local) :
on tolère un petit écart numérique (1 % du score par défaut).

À lancer sur une machine qui a les artefacts et MVTec AD :
    python -m src.protocol.verify_app --data-root data/raw/mvtec_anomaly_detection
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

from src.protocol.config import REPO_ROOT

CATEGORIES = ("metal_nut", "screw", "transistor")
CONDITIONS = ("clean", "brightness_s2", "color_temperature_s3", "shading_s3")


def methods(protocol_dir: Path) -> dict[str, str]:
    """Méthode de l'application -> variante PatchCore ; LightShift = méthode retenue sur la validation."""
    import json
    from app.models.protocol_backend import parse_method
    summary = json.loads((protocol_dir / "summary" / "study_summary.json").read_text(encoding="utf-8"))
    return {"baseline": "vanilla", "lightshift": parse_method(summary["selected_method"])[0]}


def pick_images(scores: pd.DataFrame, seed: int, category: str, n: int) -> list[str]:
    """Les n premières photos saines et les n premières défectueuses du test (ordre alphabétique)."""
    t = scores[(scores.seed == seed) & (scores.category == category) & (scores.role == "test")
               & (scores.condition == "clean") & (scores.variant == "vanilla")]
    good = sorted(t[t.label == 0].image_id.unique())[:n]
    bad = sorted(t[t.label == 1].image_id.unique())[:n]
    return good + bad


def expected(scores: pd.DataFrame, seed: int, category: str, image_id: str, variant: str, condition: str) -> float:
    r = scores[(scores.seed == seed) & (scores.category == category) & (scores.role == "test")
               & (scores.image_id == image_id) & (scores.variant == variant) & (scores.condition == condition)]
    if len(r) != 1:
        raise LookupError(f"{category}/{image_id} {variant} {condition} : {len(r)} lignes dans scores.csv.gz")
    return float(r.score.iloc[0])


def compare(rows: list[dict], tol: float) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    d["ecart_relatif"] = (d.score_app - d.score_experience).abs() / d.score_experience.abs().clip(lower=1e-9)
    d["ok"] = d.ecart_relatif <= tol
    return d


def markdown(d: pd.DataFrame, tol: float, version: str, device: str) -> str:
    ok = bool(d.ok.all())
    L = ["# Application et expérience : mêmes scores avec les vrais modèles (généré automatiquement)", "",
         f"{len(d)} analyses passées par l'API (`POST /predict`), modèle `{version}` sur `{device}`, comparées aux "
         "scores de `results/protocol/scores.csv.gz` (calculés sur Kaggle) pour la même image, la même méthode et "
         f"le même éclairage. Tolérance : {tol:.0%} du score (calculs faits sur du matériel différent).", "",
         f"**{'Vérifié' if ok else 'ÉCART'} : {int(d.ok.sum())} analyses sur {len(d)} dans la tolérance ; "
         f"écart relatif maximal {d.ecart_relatif.max():.2e}, médian {d.ecart_relatif.median():.2e}.**", "",
         "| Catégorie | Méthode | Éclairage | Analyses | Écart relatif max | Dans la tolérance |", "|---|---|---|---|---|---|"]
    for (c, m, cond), g in d.groupby(["category", "method", "condition"]):
        L.append(f"| {c} | {m} | {cond} | {len(g)} | {g.ecart_relatif.max():.2e} | {int(g.ok.sum())}/{len(g)} |")
    return "\n".join(L + [""])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "raw" / "mvtec_anomaly_detection")
    p.add_argument("--protocol-dir", type=Path, default=REPO_ROOT / "results" / "protocol")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", type=Path, default=None, help="dossier des partitions (par défaut data/splits)")
    p.add_argument("--n", type=int, default=3, help="photos saines et défectueuses par catégorie")
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--tol", type=float, default=0.01)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)

    os.environ.update(MODEL_BACKEND="protocol", MVTEC_ROOT=str(a.data_root), PROTOCOL_DIR=str(a.protocol_dir),
                      PROTOCOL_SEED=str(a.seed), WARM_UP="0")
    from fastapi.testclient import TestClient
    from app import config
    from app.api.main import create_app
    # si l'application a déjà été importée, ses réglages ont été lus avant : on les fixe ici aussi
    config.MVTEC_ROOT, config.PROTOCOL_DIR, config.PROTOCOL_SEED = a.data_root, a.protocol_dir, a.seed
    if a.splits:
        config.PROTOCOL_SPLITS = a.splits

    scores = pd.read_csv(a.protocol_dir / "scores.csv.gz")
    client = TestClient(create_app(backend="protocol", state_dir=Path(os.getenv("TMPDIR", "/tmp")) / "verify_app_state"))
    health = client.get("/health").json()
    if not health.get("model_loaded"):
        print("Modèle non chargé : vérifier results/protocol/artifacts/seed_42/*.pt", file=sys.stderr)
        return 2
    meth = methods(a.protocol_dir)
    rows, t0 = [], time.perf_counter()
    for cat in a.categories:
        for image_id in pick_images(scores, a.seed, cat, a.n):
            data = (a.data_root / cat / image_id).read_bytes()
            for cond in a.conditions:
                shift, sev = (None, None) if cond == "clean" else (cond.rsplit("_s", 1)[0], int(cond.rsplit("_s", 1)[1]))
                for method, variant in meth.items():
                    form = {"category": cat, "method": method}
                    if shift:
                        form.update(shift=shift, severity=str(sev))
                    r = client.post("/predict", data=form, files={"image": (Path(image_id).name, data, "image/png")})
                    r.raise_for_status()
                    rows.append({"category": cat, "image_id": image_id, "method": method, "variant": variant,
                                 "condition": cond, "score_app": r.json()["score"],
                                 "score_experience": expected(scores, a.seed, cat, image_id, variant, cond)})
        print(f"✓ {cat} ({time.perf_counter() - t0:.0f} s)")
    d = compare(rows, a.tol)
    out = a.out or a.protocol_dir / "verification_app"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "verification_app.csv", index=False)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    (out / "VERIFICATION_APP.md").write_text(markdown(d, a.tol, health.get("model_version", "?"), device), encoding="utf-8")
    print(f"{'✓ Vérifié' if d.ok.all() else '✗ ÉCART'} : {int(d.ok.sum())}/{len(d)} analyses dans la tolérance, "
          f"écart max {d.ecart_relatif.max():.2e}  →  {out / 'VERIFICATION_APP.md'}")
    return 0 if d.ok.all() else 1


if __name__ == "__main__":
    sys.exit(main())
