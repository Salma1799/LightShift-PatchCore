"""Backend « protocol » : l'application exécute exactement les méthodes évaluées.

Il charge les artefacts écrits par `python -m src.protocol.run_protocol --artifacts`
(results/protocol/artifacts/seed_<s>/<category>.pt) et utilise le MÊME code que les expériences
(src/protocol/patchcore.py, src/protocol/conformal.py) :

    baseline    Vanilla PatchCore, limite conforme sur la calibration sous éclairage d'origine
    b3          même modèle, limite conforme sur la calibration sous l'éclairage courant
    lightshift  méthode retenue sur la validation (results/protocol/summary/study_summary.json),
                par ex. B2-AdaBN+B3 : statistiques BatchNorm de l'éclairage courant + limite B3

Le changement d'éclairage est appliqué ici, après redimensionnement, comme dans le protocole : un
même fichier donne donc le même score dans l'application et dans scores.csv.gz.
"""

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

from app.models.base import CLEAN, Prediction
from src.protocol.config import condition_name
from src.protocol.conformal import conformal_threshold
from src.protocol.data import apply_shift_rgb, load_rgb
from src.protocol.patchcore import ALIGNMENT, CoralStats, FeatureExtractor, PatchCoreModel

# Noms des méthodes du rapport (analyze_protocol.METHOD_BASE) -> variante PatchCore
BASE_TO_VARIANT = {"B2-Instance Norm": "instance_norm", "B2-AdaBN": "adabn", "B2-CORAL": "coral",
                   "B2-Flat-field": "flatfield", "B1": "b1", "B1+B2-CORAL": "b1_coral"}


def parse_method(name: str | None) -> tuple[str, str]:
    """« B2-AdaBN+B3 » -> ("adabn", "target") ; « B3 » -> ("vanilla", "target") ; « B1 » -> ("b1", "source")."""
    if not name or name == "Vanilla":
        return "vanilla", "source"
    if name == "B3":
        return "vanilla", "target"
    target = name.endswith("+B3")
    base = name.removesuffix("+B3")
    if base not in BASE_TO_VARIANT:
        raise ValueError(f"Méthode inconnue : {name}")
    return BASE_TO_VARIANT[base], "target" if target else "source"


class ProtocolModel:
    name = "protocol"
    applies_shift_itself = True

    def __init__(self, protocol_dir: Path, seed: int, categories: list[str], repo_root: Path | None = None,
                 splits_dir: Path | None = None):
        self.dir = Path(protocol_dir)
        self.seed = seed
        self.categories = categories
        self.repo_root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
        self.splits_dir = Path(splits_dir) if splits_dir else self.repo_root / "data" / "splits"
        self.art_dir = self.dir / "artifacts" / f"seed_{seed}"
        summary = self.dir / "summary" / "study_summary.json"
        self.summary = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None
        self.selected = (self.summary or {}).get("selected_method")
        self.lightshift = parse_method(self.selected) if self.selected else None
        info = self.dir / "run_info.json"
        commit = json.loads(info.read_text(encoding="utf-8")).get("git_commit", "")[:7] if info.exists() else "?"
        self.version = f"protocole-graine{seed}-{commit}"
        self._lock = threading.Lock()
        self._arts, self._models, self._coral_cache = {}, {}, {}
        self._extractor = None

    # ------------------------------------------------------------------ disponibilité
    def available_categories(self) -> list[str]:
        return [c for c in self.categories if (self.art_dir / f"{c}.pt").exists()]

    def is_ready(self) -> bool:
        return bool(self.available_categories())

    def warm_up(self, categories, methods) -> None:
        for c in self.available_categories():
            try:
                self._load(c)
            except Exception:
                pass

    # ------------------------------------------------------------------ chargement
    def _load(self, category: str):
        with self._lock:
            if category in self._models:
                return self._arts[category], self._models[category]
            path = self.art_dir / f"{category}.pt"
            if not path.exists():
                raise FileNotFoundError(f"Artefacts du protocole introuvables : {path}")
            art = torch.load(path, map_location="cpu", weights_only=False)
            cfg = art["config"]
            pc = cfg["patchcore"]
            if self._extractor is None:
                self._extractor = FeatureExtractor(pc["backbone"], pc["layers"], pc.get("pretrained", True), None,
                                                   cfg["image_size"])
            expected = art.get("weights_fingerprint")
            if expected and expected != self._extractor.weights_fingerprint:
                raise RuntimeError("Les poids du réseau chargés diffèrent de ceux utilisés pour les expériences "
                                   "(version de timm ou de torchvision différente ?) : les scores ne seraient pas comparables.")
            dev = self._extractor.device
            models = {}
            for v in art["variants"]:
                ex = self._extractor if ALIGNMENT[v] != "adabn" else _clone(self._extractor)
                m = PatchCoreModel(v, ex, pc["coreset_ratio"], pc.get("coreset_projection_dim", 128), self.seed,
                                   pc.get("map_sigma", 4), cfg.get("b2", {}).get("coral_reg", 0.01))
                m.bank = art["banks"]["vanilla" if v == "coral" else v].float().to(dev)
                if v in art.get("source_bn", {}):
                    m.source_bn = [(a.float().to(dev), b.float().to(dev)) for a, b in art["source_bn"][v]]
                coral_src = art.get("coral_sources", {}).get(v) or (art.get("coral_source") if v == "coral" else None)
                if ALIGNMENT[v] == "coral" and coral_src:
                    m.source_moments = CoralStats(coral_src["mean"].to(dev), coral_src["cov"].to(dev))
                models[v] = m
            self._arts[category], self._models[category] = art, models
            return art, models

    # ------------------------------------------------------------------ méthodes -> variante
    def _variant(self, method: str) -> tuple[str, str]:
        if method in ("baseline",):
            return "vanilla", "source"
        if method == "b3":
            return "vanilla", "target"
        if method == "lightshift":
            if self.lightshift is None:
                raise NotImplementedError("Aucune méthode retenue : lancez d'abord src.protocol.analyze_protocol.")
            return self.lightshift
        raise ValueError(method)

    def _adapt(self, category, art, model, condition):
        v = model.variant
        name = condition_name(*condition)
        if model.align == "adabn":
            bn = art["variants"][v]["adabn_bn"].get(name)
            model.target_bn = ([(a.float().to(model.extractor.device), b.float().to(model.extractor.device)) for a, b in bn]
                               if bn else model.source_bn)
        elif model.align == "coral":
            key = (category, v, name)
            if key not in self._coral_cache:
                self._coral_cache[key] = self._coral_for(category, art, model, condition)
            model.coral = self._coral_cache[key]

    def _coral_for(self, category, art, model, condition):
        """CORAL a besoin des images d'ADAPTATION du protocole (MVTec AD) sous l'éclairage courant."""
        from src.protocol.splits import read_split
        split = self.splits_dir / f"seed_{self.seed}" / f"{category}.csv"
        if not split.exists():
            raise NotImplementedError("CORAL a besoin des images d'adaptation MVTec (data/splits et data/raw).")
        rows = [r for r in read_split(split) if r["role"] == "adapt"]
        size = art["config"]["image_size"]
        path = lambda p: Path(p) if Path(p).is_absolute() else self.repo_root / p
        imgs = [apply_shift_rgb(load_rgb(path(r["path"]), size), *condition) for r in rows]
        model.adapt(imgs)
        return model.coral

    # ------------------------------------------------------------------ interface du modèle
    def predict(self, image_rgb: np.ndarray, category: str, method: str, condition=CLEAN) -> Prediction:
        art, models = self._load(category)
        variant, _ = self._variant(method)
        model = models[variant]
        size = art["config"]["image_size"]
        img = cv2.resize(image_rgb, (size, size), interpolation=cv2.INTER_AREA)
        img = apply_shift_rgb(img, *condition)
        with self._lock:
            self._adapt(category, art, model, condition)
            scores, maps = model.score([img], with_maps=True)
        return Prediction(score=float(scores[0]), anomaly_map=maps[0].astype(np.float32), processed_image=img)

    def default_threshold(self, category: str, method: str) -> float:
        art, _ = self._load(category)
        variant, _ = self._variant(method)
        return float(conformal_threshold(art["variants"][variant]["source_calibration_scores"], art["config"]["alpha"]))

    def auto_threshold(self, category: str, method: str, condition=CLEAN):
        variant, kind = self._variant(method)
        if kind != "target":
            return None
        art, _ = self._load(category)
        scores = art["variants"][variant]["target_calibration_scores"].get(condition_name(*condition))
        if scores is None:
            return None
        return float(conformal_threshold(scores, art["config"]["alpha"]))


def _clone(extractor):
    import copy
    return copy.deepcopy(extractor)
