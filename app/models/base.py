"""Interface commune à tous les modèles de l'application.

    predict(image_rgb, category, method, condition) -> Prediction
    default_threshold(category, method) -> float          limite « source » (éclairage d'origine)
    auto_threshold(category, method, condition) -> float | None
        limite recalculée pour un éclairage (B3), à partir d'images NORMALES réservées ; None si
        aucune image de calibration n'est disponible pour ce modèle
    is_ready() -> bool

`condition` = (shift, severity) quand l'éclairage a été simulé par l'application, (None, None) sinon.
Un modèle dont l'attribut `applies_shift_itself` vaut True reçoit l'image D'ORIGINE et applique
lui-même le changement d'éclairage, exactement comme le protocole d'évaluation.
"""

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

Condition = tuple  # (shift | None, severity | None)
CLEAN = (None, None)


@dataclass
class Prediction:
    score: float              # score d'anomalie image (plus haut = plus suspect)
    anomaly_map: np.ndarray   # carte (H, W) float, même taille que l'image ou redimensionnable
    map_threshold: Optional[float] = None  # limite pour colorer la carte (sinon : limite image)
    processed_image: Optional[np.ndarray] = None  # image réellement analysée, si le modèle l'a transformée


class AnomalyModel(Protocol):
    name: str
    version: str

    def predict(self, image_rgb: np.ndarray, category: str, method: str, condition: Condition = CLEAN) -> Prediction: ...

    def default_threshold(self, category: str, method: str) -> float: ...

    def auto_threshold(self, category: str, method: str, condition: Condition) -> Optional[float]: ...

    def is_ready(self) -> bool: ...
