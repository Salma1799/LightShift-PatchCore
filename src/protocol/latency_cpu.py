"""QR5 sur processeur : latence d'une image avec les VRAIS modèles de l'étude (artefacts de la graine 42).

Les latences de l'étude ont été mesurées sur le GPU T4 de Kaggle. Une ligne de contrôle qualité tourne souvent sur
un simple processeur : ce script refait la même mesure (même fonction `_latency` que run_protocol : 5 passages
d'échauffement puis 30 répétitions, carte de chaleur comprise), en forçant le processeur, avec les banques et les
réglages enregistrés dans les artefacts. Il écrit results/protocol/costs_cpu.csv, que `analyze_protocol` ajoute au
tableau des coûts (section 8 du rapport).

B3 ne change que le seuil : sa latence est celle de la variante dont il reprend les scores.

À lancer sur la machine qui a les artefacts et MVTec AD :
    python -m src.protocol.latency_cpu --data-root data/raw/mvtec_anomaly_detection
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")          # forcer le processeur, même sur une machine avec GPU

import argparse
import platform
from pathlib import Path

import pandas as pd
import torch

from src.protocol.config import REPO_ROOT
from src.protocol.data import load_rgb
from src.protocol.run_protocol import _latency


def cpu_name() -> str:
    name = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return name


def test_image(splits_dir: Path, data_root: Path, seed: int, category: str, size: int):
    """Première photo du test (ordre du fichier de partition), lue depuis le MVTec AD local."""
    s = pd.read_csv(splits_dir / f"seed_{seed}" / f"{category}.csv")
    row = s[s.role == "test"].iloc[0]
    path = data_root / category / row.image_id
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable : vérifier --data-root")
    return load_rgb(path, size)


def measure(protocol_dir: Path, data_root: Path, splits_dir: Path, seed: int, categories: list[str],
            variants: list[str] | None, warmup: int, repeats: int) -> pd.DataFrame:
    from app.models.protocol_backend import ProtocolModel
    pm = ProtocolModel(protocol_dir, seed, categories, splits_dir=splits_dir)
    found = pm.available_categories()
    if not found:
        raise SystemExit(f"Aucun artefact dans {pm.art_dir} : copier les artefacts de la graine {seed} d'abord.")
    rows = []
    for cat in found:
        art, models = pm._load(cat)
        img = test_image(splits_dir, data_root, seed, cat, art["config"]["image_size"])
        for v, m in models.items():
            if variants and v not in variants:
                continue
            if m.align in ("adabn", "dua", "coral"):
                continue      # ces variantes dépendent d'un état adapté à un éclairage ; hors de cette mesure
            lat = _latency(m, img, warmup, repeats, torch.device("cpu"))
            rows.append({"seed": seed, "category": cat, "variant": v, "device": "cpu", "cpu": cpu_name(),
                         "threads": torch.get_num_threads(), "bank_patches": int(m.bank.shape[0]),
                         "latency_cpu_p50_ms": lat["latency_p50_ms"], "latency_cpu_p95_ms": lat["latency_p95_ms"],
                         "latency_cpu_mean_ms": lat["latency_mean_ms"], "latency_repeats": repeats,
                         "latency_warmup": warmup})
            print(f"  [{cat}] {v:<14} p50 = {lat['latency_p50_ms']:7.1f} ms   p95 = {lat['latency_p95_ms']:7.1f} ms")
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--protocol-dir", type=Path, default=REPO_ROOT / "results" / "protocol")
    ap.add_argument("--splits", type=Path, default=REPO_ROOT / "data" / "splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--categories", nargs="*", default=["metal_nut", "screw", "transistor", "carpet"])
    ap.add_argument("--variants", nargs="*", help="par défaut toutes celles des artefacts qui ne dépendent pas d'un éclairage")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--out", type=Path, help="par défaut <protocol-dir>/costs_cpu.csv")
    a = ap.parse_args(argv)
    print(f"Processeur : {cpu_name()} ({torch.get_num_threads()} fils)")
    d = measure(a.protocol_dir, a.data_root, a.splits, a.seed, a.categories, a.variants, a.warmup, a.repeats)
    out = a.out or a.protocol_dir / "costs_cpu.csv"
    d.to_csv(out, index=False)
    print(f"✓ {out} ({len(d)} lignes). Relancer `python -m src.protocol.analyze_protocol` pour l'ajouter au rapport.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
