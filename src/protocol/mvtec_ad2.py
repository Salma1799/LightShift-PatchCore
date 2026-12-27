"""Validation externe sur MVTec AD 2 : de VRAIS changements d'éclairage, jamais vus pendant les réglages.

Protocole figé le 27/12/2026, AVANT tout calcul sur MVTec AD 2 (voir docs/MVTEC_AD2.md) :

- catégories : sheet_metal et fruit_jelly (les plus légères à télécharger avec vial) ; graine 42 ;
- PatchCore inchangé (configs/protocol.yaml) : WRN50-2, layer2 + layer3, coreset 10 %, image ENTIÈRE
  ramenée à 256 × 256 (comme pour MVTec AD) ;
- banque : toutes les images de train/good (éclairage régulier) ;
- calibration : validation/good (éclairage régulier), limite conforme α = 0,10 ;
- méthodes : Vanilla, B2-Instance Norm (la méthode retenue, qui n'a besoin d'aucune image du nouvel
  éclairage) et B1 (banque invariante, même budget). CORAL et AdaBN sont exclus : ils demandent des
  images normales de chaque nouvel éclairage, que MVTec AD 2 ne fournit pas hors du test ;
- test : test_public (seule partie avec étiquettes), l'éclairage est dans le nom du fichier
  (regular, overexposed, underexposed, shift_1…) ;
- deux décisions :
    « limite d'origine » : la limite calculée sur validation/good, en éclairage régulier ;
    « B3, autres éclairages » (exploratoire) : pour un éclairage modifié L, limite conforme calculée sur
      les pièces saines de test_public prises sous les AUTRES éclairages modifiés (jamais sous L, jamais
      en éclairage régulier), puis appliquée sous L seulement. Il n'y a que 4 ou 5 pièces saines par
      éclairage : B3 sous L lui-même demanderait au moins 9 images pour α = 0,10.

Usage : python -m src.protocol.mvtec_ad2 --data-root <dossier MVTec AD 2> [--categories sheet_metal fruit_jelly]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.protocol.config import load_config
from src.protocol.conformal import conformal_threshold, min_calibration_size
from src.protocol.data import load_mask, load_rgb
from src.protocol.metrics import au_pro, auroc, confusion, paired_bootstrap
from src.protocol.patchcore import FeatureExtractor, build_models

CATEGORIES = ("sheet_metal", "fruit_jelly")
VARIANTS = ("vanilla", "instance_norm", "b1")
NOMS = {"vanilla": "Vanilla", "instance_norm": "B2-Instance Norm", "b1": "B1"}
DECISIONS = {"origine": "limite d'origine", "b3_autres": "B3, autres éclairages"}
REGULAR = "regular"
_LIGHT = re.compile(r"_(regular|overexposed|underexposed|shift_\d+)$")
EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ===================================================================== données
def lighting(path: str | Path) -> str:
    """Éclairage d'une image d'après son nom (ex. 003_overexposed.png -> overexposed)."""
    m = _LIGHT.search(Path(path).stem)
    if not m:
        raise ValueError(f"Éclairage introuvable dans le nom : {path}")
    return m.group(1)


def find_category(root: Path, category: str) -> Path:
    """Dossier de la catégorie, où qu'il soit sous `root` (les archives ajoutent parfois un niveau)."""
    for p in [root / category, *sorted(root.rglob(category))]:
        if (p / "train" / "good").is_dir() and (p / "test_public").is_dir():
            return p
    raise FileNotFoundError(f"{category} introuvable sous {root} (train/good et test_public attendus)")


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXT) if folder.is_dir() else []


def list_category(root: Path, category: str) -> dict:
    base = find_category(root, category)
    test = []
    for kind, label in (("good", 0), ("bad", 1)):
        for p in _images(base / "test_public" / kind):
            mask = base / "test_public" / "ground_truth" / "bad" / f"{p.stem}_mask.png"
            test.append({"image_id": f"test_public/{kind}/{p.name}", "path": p, "label": label,
                         "lighting": lighting(p), "mask": mask if label and mask.exists() else None})
    d = {"bank": _images(base / "train" / "good"), "calibration": _images(base / "validation" / "good"),
         "test": test}
    if not d["bank"] or not d["calibration"] or not test:
        raise ValueError(f"{category} : banque, validation ou test_public vide dans {base}")
    return d


# ===================================================================== scores
def run_category(cfg: dict, root: Path, category: str, variants, seed: int, extractor, with_pixels: bool = True):
    size = cfg["data"]["image_size"]
    d = list_category(root, category)
    load = lambda paths: [load_rgb(p, size) for p in paths]
    t0 = time.perf_counter()
    models = build_models(cfg, variants, load(d["bank"]), seed, extractor=extractor)
    build_s = time.perf_counter() - t0
    calib = load(d["calibration"])
    test_imgs = load([r["path"] for r in d["test"]])
    masks = np.stack([load_mask(r["mask"], size) for r in d["test"]]) if with_pixels else None
    rows, pix = [], []
    for v in variants:
        m = models[v]
        s_cal, _ = m.score(calib, with_maps=False)
        rows += [{"category": category, "variant": v, "role": "calibration", "image_id": f"validation/good/{p.name}",
                  "lighting": REGULAR, "label": 0, "score": float(s)} for p, s in zip(d["calibration"], s_cal)]
        s_test, maps = m.score(test_imgs, with_maps=with_pixels)
        rows += [{"category": category, "variant": v, "role": "test", "image_id": r["image_id"],
                  "lighting": r["lighting"], "label": r["label"], "score": float(s)} for r, s in zip(d["test"], s_test)]
        if with_pixels:
            light = np.array([r["lighting"] for r in d["test"]])
            for name, sel in [(REGULAR, light == REGULAR), ("tous modifiés", light != REGULAR)]:
                if masks[sel].any():
                    pix.append({"category": category, "variant": v, "lighting": name,
                                "au_pro": au_pro(masks[sel], maps[sel], fpr_limit=0.3)})
    info = {"category": category, "bank_images": len(d["bank"]), "calibration_images": len(d["calibration"]),
            "test_images": len(d["test"]), "build_seconds_all_variants": round(build_s, 1),
            "bank_patches": {v: int(models[v].bank.shape[0]) for v in variants}}
    return rows, pix, info


# ===================================================================== décisions et métriques
def decisions(scores: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Une ligne par image de test, méthode et décision, avec la limite utilisée et la prédiction."""
    out = []
    n_min = min_calibration_size(alpha)
    for (cat, v), g in scores.groupby(["category", "variant"]):
        thr0 = conformal_threshold(g[g.role == "calibration"].score.to_numpy(), alpha)
        t = g[g.role == "test"]
        for light, gl in t.groupby("lighting"):
            out.append(gl.assign(decision="origine", threshold=thr0))
            if light == REGULAR:
                continue
            others = t[(t.label == 0) & ~t.lighting.isin([light, REGULAR])].score.to_numpy()
            if len(others) >= n_min:
                out.append(gl.assign(decision="b3_autres", threshold=conformal_threshold(others, alpha)))
    d = pd.concat(out, ignore_index=True)
    d["pred"] = d.score > d.threshold
    return d


def _rates(labels, pred) -> dict:
    y, p = np.asarray(labels).astype(bool), np.asarray(pred).astype(bool)
    tp, fp, fn, tn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()
    return {"recall": tp / (tp + fn) if tp + fn else np.nan, "fpr": fp / (fp + tn) if fp + tn else np.nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            "normales": int((~y).sum()), "defauts": int(y.sum()), "fausses_alertes": int(fp), "defauts_manques": int(fn)}


def metrics_table(dec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cat, v, dname), g in dec.groupby(["category", "variant", "decision"]):
        for light, gl in list(g.groupby("lighting")) + [("tous modifiés", g[g.lighting != REGULAR])]:
            if gl.empty:
                continue
            r = {"category": cat, "variant": v, "decision": dname, "lighting": light,
                 "auroc": auroc(gl.label, gl.score) if gl.label.nunique() == 2 else np.nan}
            r.update(_rates(gl.label, gl.pred))
            rows.append(r)
    return pd.DataFrame(rows)


def bootstrap_shifted(dec: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Rappel, FPR et F1 regroupés sur tous les éclairages modifiés des catégories, avec intervalle
    bootstrap (images rééchantillonnées dans chaque bloc catégorie × éclairage, normales et défauts à
    part, limites fixées), et différence appariée face à Vanilla pour la même décision."""
    s = dec[dec.lighting != REGULAR]
    out = []
    for dname, gd in s.groupby("decision"):
        blocks = []
        for _, gb in gd.groupby(["category", "lighting"]):
            wide = gb.pivot_table(index=["image_id", "label"], columns="variant", values="pred", aggfunc="first")
            wide = wide.dropna().reset_index()
            blocks.append({"labels": wide.label.to_numpy(),
                           **{f"pred_{v}": wide[v].to_numpy().astype(bool) for v in wide.columns if v in VARIANTS}})
        variants = [v for v in VARIANTS if all(f"pred_{v}" in b for b in blocks)]

        def stat(metric, v, ref=None):
            def f(gs):
                lab = np.concatenate([g["labels"] for g in gs])
                val = _rates(lab, np.concatenate([g[f"pred_{v}"] for g in gs]))[metric]
                if ref is None:
                    return val
                return val - _rates(lab, np.concatenate([g[f"pred_{ref}"] for g in gs]))[metric]
            return f

        for v in variants:
            for metric in ("recall", "fpr", "f1"):
                obs, lo, hi = paired_bootstrap(blocks, stat(metric, v), n_boot, seed=seed)
                r = {"decision": dname, "variant": v, "metric": metric, "value": obs, "ci_low": lo, "ci_high": hi}
                if v != "vanilla" and "vanilla" in variants:
                    r["delta_vs_vanilla"], r["delta_low"], r["delta_high"] = paired_bootstrap(
                        blocks, stat(metric, v, "vanilla"), n_boot, seed=seed)
                out.append(r)
    return pd.DataFrame(out)


# ===================================================================== rapport
def _f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def markdown(m: pd.DataFrame, boot: pd.DataFrame, pix: pd.DataFrame, info: list, alpha: float) -> str:
    L = ["# MVTec AD 2 : validation sous de vrais changements d'éclairage (généré automatiquement)", "",
         "Protocole figé avant le calcul : [`docs/MVTEC_AD2.md`](../../docs/MVTEC_AD2.md). Banque sur train/good et "
         f"limite conforme (α = {_f(alpha, 2)}) sur validation/good, tous deux en éclairage régulier ; test sur "
         "test_public. Rien n'a été réglé sur ces images.", ""]
    L += ["| Catégorie | Banque | Calibration | Test | Construction des 3 banques |", "|---|---|---|---|---|"]
    L += [f"| {i['category']} | {i['bank_images']} | {i['calibration_images']} | {i['test_images']} | "
          f"{_f(i['build_seconds_all_variants'], 1)} s |" for i in info]
    for dname in DECISIONS:
        b = boot[boot.decision == dname]
        if b.empty:
            continue
        L += ["", f"## Tous les éclairages modifiés réunis — {DECISIONS[dname]}", "",
              "Intervalles bootstrap à 95 % ; Δ = différence appariée face à Vanilla (mêmes images).", "",
              "| Méthode | Rappel | Fausses alertes (FPR) | F1 | ΔF1 vs Vanilla | ΔFPR vs Vanilla |", "|---|---|---|---|---|---|"]
        for v in VARIANTS:
            bv = b[b.variant == v].set_index("metric")
            if bv.empty:
                continue
            cell = lambda k: f"{_f(bv.loc[k, 'value'])} [{_f(bv.loc[k, 'ci_low'])} ; {_f(bv.loc[k, 'ci_high'])}]"
            delta = lambda k: ("–" if "delta_vs_vanilla" not in bv or pd.isna(bv.loc[k].get("delta_vs_vanilla"))
                               else f"{bv.loc[k, 'delta_vs_vanilla']:+.3f} [{bv.loc[k, 'delta_low']:+.3f} ; "
                                    f"{bv.loc[k, 'delta_high']:+.3f}]".replace(".", ",").replace("-", "−"))
            L.append(f"| {NOMS[v]} | {cell('recall')} | {cell('fpr')} | {cell('f1')} | {delta('f1')} | {delta('fpr')} |")
    L += ["", "## Par catégorie et par éclairage (limite d'origine)", "",
          "| Catégorie | Éclairage | Méthode | AUROC | Rappel | FPR | F1 | Normales / défauts |", "|---|---|---|---|---|---|---|---|"]
    order = lambda s: (s != REGULAR, s == "tous modifiés", s)
    mo = m[m.decision == "origine"]
    for cat in mo.category.unique():
        mc = mo[mo.category == cat]
        for light in sorted(mc.lighting.unique(), key=order):
            for v in VARIANTS:
                r = mc[(mc.lighting == light) & (mc.variant == v)]
                if r.empty:
                    continue
                r = r.iloc[0]
                L.append(f"| {cat} | {light} | {NOMS[v]} | {_f(r.auroc)} | {_f(r.recall)} | {_f(r.fpr)} | {_f(r.f1)} | "
                         f"{r.normales} / {r.defauts} |")
    if not pix.empty:
        L += ["", "## Localisation (AU-PRO, FPR pixel ≤ 0,3)", "", "| Catégorie | Éclairage | " +
              " | ".join(NOMS[v] for v in VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
        for (cat, light), g in pix.groupby(["category", "lighting"], sort=False):
            g = g.set_index("variant")
            L.append(f"| {cat} | {light} | " + " | ".join(_f(g.au_pro.get(v)) for v in VARIANTS) + " |")
    L += ["", "Peu d'images par éclairage (4 ou 5 pièces saines, 15 défauts) : les chiffres par éclairage sont "
          "indicatifs, seuls les totaux regroupés ont des intervalles. Les images AD 2 ne sont pas carrées : "
          "les ramener à 256 × 256 les déforme, pour toutes les méthodes de la même façon.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--categories", nargs="+", default=list(CATEGORIES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("results/mvtec_ad2"))
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--no-pixels", action="store_true", help="ne pas calculer l'AU-PRO")
    p.add_argument("--override", nargs="*", default=[], help="clé=valeur (tests), ex. patchcore.backbone=resnet18")
    a = p.parse_args(argv)
    ov = {}
    for kv in a.override:
        k, v = kv.split("=", 1)
        ov[k] = json.loads(v) if v[:1] in "[{0123456789-" or v in ("true", "false") else v
    cfg = load_config(a.config, ov)
    alpha = cfg["decision"]["alpha"]
    torch.manual_seed(a.seed)
    pc = cfg["patchcore"]
    ex = FeatureExtractor(pc["backbone"], pc["layers"], pc.get("pretrained", True), None, cfg["data"]["image_size"])
    rows, pix, info = [], [], []
    for cat in a.categories:
        r, px, inf = run_category(cfg, a.data_root, cat, VARIANTS, a.seed, ex, with_pixels=not a.no_pixels)
        rows += r; pix += px; info.append(inf)
        print(f"✓ {cat} : {inf['test_images']} images de test, banques en {inf['build_seconds_all_variants']} s")
    a.out.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(a.out / "scores.csv.gz", index=False)
    dec = decisions(scores, alpha)
    m = metrics_table(dec)
    m.to_csv(a.out / "metrics.csv", index=False)
    boot = bootstrap_shifted(dec, a.bootstrap, a.seed)
    boot.to_csv(a.out / "bootstrap.csv", index=False)
    pixdf = pd.DataFrame(pix)
    pixdf.to_csv(a.out / "pixel_metrics.csv", index=False)
    (a.out / "run_info.json").write_text(json.dumps({"seed": a.seed, "alpha": alpha, "categories": info,
                                                     "device": str(ex.device)}, indent=2), encoding="utf-8")
    (a.out / "RESULTATS_MVTEC_AD2.md").write_text(markdown(m, boot, pixdf, info, alpha), encoding="utf-8")
    print(f"✓ Résultats : {a.out / 'RESULTATS_MVTEC_AD2.md'}")


if __name__ == "__main__":
    main()
