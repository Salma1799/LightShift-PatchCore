"""STFPM : un modèle de nature différente de PatchCore, pour situer sa robustesse (sujet, §4.3).

STFPM (Wang, Wu, Huang et Wang, « Student-Teacher Feature Pyramid Matching for Anomaly Detection », BMVC 2021) :
un réseau « professeur » préentraîné sur ImageNet reste figé ; un « élève » de même architecture, initialisé au
hasard, apprend à reproduire ses caractéristiques (couches 1 à 3) sur les seules pièces saines. Sur une pièce
abîmée, l'élève imite mal le professeur là où se trouve le défaut. PatchCore, lui, n'apprend rien : il compare à une
mémoire de patchs. Les deux familles réagissent donc différemment à un changement de lumière.

Même protocole que PatchCore, pour que la comparaison soit juste : mêmes partitions (graine 42 par défaut), l'élève
apprend sur les images de la BANQUE seulement, même redimensionnement (256 × 256), mêmes 16 éclairages ; limite
conforme « d'origine » (calibration sous l'éclairage d'origine) et B3 (calibration sous l'éclairage cible). Les
scores sont écrits au format de results/protocol/scores.csv.gz (variante « stfpm »).

    python -m src.protocol.stfpm --data-root <MVTec AD> [--seed 42] [--epochs 100] [--out results/stfpm]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.protocol.config import condition_name, conditions, load_config
from src.protocol.data import apply_shift_rgb, load_mask, load_rgb
from src.protocol.metrics import au_pro
from src.protocol.patchcore import IMAGENET_MEAN, IMAGENET_STD
from src.protocol.run_protocol import _abs, load_partition

COLUMNS = ["seed", "category", "condition", "shift", "severity", "variant", "state", "role", "image_id",
           "label", "defect_type", "score"]


class STFPM:
    def __init__(self, backbone: str = "resnet18.tv_in1k", layers=(1, 2, 3), image_size: int = 256,
                 device=None, pretrained: bool = True, seed: int = 0):
        import timm
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = image_size
        self.teacher = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=layers).to(self.device).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.student = timm.create_model(backbone, pretrained=False, features_only=True, out_indices=layers).to(self.device)
        self.seed = seed
        self.history: list[float] = []
        self.fit_seconds = 0.0

    def _x(self, images: list) -> torch.Tensor:
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return (x - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)

    @staticmethod
    def _layer_maps(ft, fs):
        """Écart par position : 0,5 × ‖t/‖t‖ − s/‖s‖‖² (normalisation sur les canaux), une carte par couche."""
        return [0.5 * ((F.normalize(t, dim=1) - F.normalize(s, dim=1)) ** 2).sum(1) for t, s in zip(ft, fs)]

    def fit(self, images: list, epochs: int = 100, batch_size: int = 16, lr: float = 0.4, log=print):
        """Réglages de l'article : SGD, lr 0,4, momentum 0,9, décroissance des poids 1e-4."""
        t0 = time.perf_counter()
        opt = torch.optim.SGD(self.student.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        g = torch.Generator().manual_seed(self.seed)
        x_all = self._x(images)
        n = len(images)
        self.student.train()
        for ep in range(epochs):
            perm = torch.randperm(n, generator=g)
            tot = 0.0
            for i in range(0, n, batch_size):
                x = x_all[perm[i:i + batch_size].to(self.device)]
                with torch.no_grad():
                    ft = self.teacher(x)
                loss = sum(m.mean(dim=(1, 2)).mean() for m in self._layer_maps(ft, self.student(x)))
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(x)
            self.history.append(tot / n)
            if log and (ep + 1) % max(1, epochs // 5) == 0:
                log(f"    époque {ep + 1}/{epochs} : perte {self.history[-1]:.4f}")
        self.student.eval()
        self.fit_seconds = time.perf_counter() - t0
        return self

    @torch.no_grad()
    def score(self, images: list, batch_size: int = 16, with_maps: bool = True):
        """Carte = produit des cartes des couches ramenées à la taille de l'image ; score = maximum de la carte."""
        scores, maps = [], []
        for i in range(0, len(images), batch_size):
            x = self._x(images[i:i + batch_size])
            layer = self._layer_maps(self.teacher(x), self.student(x))
            m = torch.ones(x.shape[0], self.image_size, self.image_size, device=self.device)
            for lm in layer:
                m = m * F.interpolate(lm.unsqueeze(1), size=(self.image_size, self.image_size), mode="bilinear",
                                      align_corners=False).squeeze(1)
            scores.append(m.flatten(1).max(1).values.cpu())
            if with_maps:
                maps.append(m.cpu())
        s = torch.cat(scores).numpy().astype(np.float64)
        return s, (torch.cat(maps).numpy() if with_maps else None)


def latency_ms(model: STFPM, image, warmup: int = 5, repeats: int = 30) -> dict:
    for _ in range(warmup):
        model.score([image], with_maps=False)
    t = []
    for _ in range(repeats):
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.score([image], with_maps=False)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return {"latency_p50_ms": float(np.percentile(t, 50)), "latency_p95_ms": float(np.percentile(t, 95))}


def run_category(cfg, seed, category, conds, epochs, out_rows, pixel_rows, info, backbone, pretrained, device, log=print):
    size = cfg["data"]["image_size"]
    part = load_partition(cfg, seed, category)
    by_role = {r: [row for row in part if row["role"] == r] for r in ("bank", "calibration", "validation", "test")}
    imgs = {role: [load_rgb(_abs(r["path"]), size) for r in rows] for role, rows in by_role.items()}
    masks = {role: np.stack([load_mask(_abs(r["mask_path"]) if r["mask_path"] else None, size) for r in by_role[role]])
             for role in ("validation", "test")}
    log(f"  [{category}] apprentissage de l'élève sur {len(imgs['bank'])} images de la banque, {epochs} époques")
    m = STFPM(backbone, image_size=size, device=device, pretrained=pretrained, seed=seed).fit(imgs["bank"], epochs, log=log)

    def emit(rows, scores, state, cond, role):
        shift, sev = cond
        for r, s in zip(rows, scores):
            out_rows.append((seed, category, condition_name(shift, sev), shift or "none", sev or 0, "stfpm", state,
                             role, r["image_id"], r["label"], r["defect_type"], float(s)))

    s, _ = m.score(imgs["calibration"], with_maps=False)
    emit(by_role["calibration"], s, "source", (None, None), "calibration")
    for cond in conds:
        shifted = {role: [apply_shift_rgb(im, *cond) for im in imgs[role]] for role in ("calibration", "validation", "test")}
        s, _ = m.score(shifted["calibration"], with_maps=False)
        emit(by_role["calibration"], s, "adapted", cond, "calibration")
        for role in ("validation", "test"):
            s, maps = m.score(shifted[role], with_maps=True)
            emit(by_role[role], s, "adapted", cond, role)
            pixel_rows.append({"seed": seed, "category": category, "condition": condition_name(*cond),
                               "shift": cond[0] or "none", "severity": cond[1] or 0, "variant": "stfpm", "role": role,
                               "au_pro": au_pro(masks[role], maps, cfg["statistics"].get("au_pro_fpr_limit", 0.3))})
    info[category] = {"bank_images": len(imgs["bank"]), "epochs": epochs, "fit_seconds": round(m.fit_seconds, 1),
                      "final_loss": m.history[-1] if m.history else None, **latency_ms(m, imgs["test"][0])}
    log(f"  [{category}] fait : apprentissage {m.fit_seconds:.0f} s, latence p50 {info[category]['latency_p50_ms']:.1f} ms")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config")
    p.add_argument("--data-root")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--categories", nargs="*")
    p.add_argument("--epochs", type=int, default=None, help="par défaut 100 sur GPU (article), 30 sur CPU")
    p.add_argument("--backbone", default="resnet18.tv_in1k")
    p.add_argument("--no-pretrained", action="store_true", help="tests seulement")
    p.add_argument("--device")
    p.add_argument("--severities", type=int, nargs="*")
    p.add_argument("--out", type=Path, default=Path("results/stfpm"))
    p.add_argument("--override", nargs="*", default=[])
    a = p.parse_args(argv)
    ov = {"splits.seeds": [a.seed]}
    if a.data_root:
        ov["data.root"] = a.data_root
    if a.categories:
        ov["data.categories"] = a.categories
    if a.severities:
        ov["shifts.severities"] = a.severities
    for kv in a.override:
        k, v = kv.split("=", 1)
        ov[k] = json.loads(v) if v[:1] in "[{0123456789-" or v in ("true", "false") else v
    cfg = load_config(a.config, ov)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = a.epochs or (100 if device.startswith("cuda") else 30)
    conds = conditions(cfg)
    rows, pix, info = [], [], {}
    t0 = time.perf_counter()
    print(f"STFPM | appareil {device} | graine {a.seed} | {len(conds)} éclairages | {epochs} époques")
    for cat in cfg["data"]["categories"]:
        run_category(cfg, a.seed, cat, conds, epochs, rows, pix, info, a.backbone, not a.no_pretrained, device)
    out = _abs(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out / "scores.csv.gz", index=False)
    pd.DataFrame(pix).to_csv(out / "pixel_metrics.csv", index=False)
    (out / "run_info.json").write_text(json.dumps({"model": "STFPM", "backbone": a.backbone, "seed": a.seed,
        "device": device, "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "epochs": epochs, "categories": info, "duration_minutes": round((time.perf_counter() - t0) / 60, 1)},
        indent=2), encoding="utf-8")
    print(f"✓ STFPM : {len(rows)} scores → {out / 'scores.csv.gz'}")


if __name__ == "__main__":
    main()
