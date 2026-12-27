"""Accès aux images MVTec AD originales et application des changements d'éclairage.

Les changements d'éclairage sont appliqués À LA VOLÉE avec la fonction du membre 1
(src/augmentation/lighting_shifts.py), après redimensionnement. Les cinq transformations sont
ponctuelles (luminosité, contraste, gamma, température) ou varient lentement dans l'image (gradient
d'ombrage) : les appliquer avant ou après le redimensionnement donne le même résultat, aux arrondis près.
Il n'est donc plus nécessaire de générer data/processed/ pour évaluer le protocole.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.augmentation.lighting_shifts import apply_shift as _apply_shift_bgr

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class ImageRecord:
    image_id: str          # ex. "train/good/012.png" ou "test/scratch_head/003.png"
    category: str
    source_split: str      # "train" ou "test" (dossier officiel)
    defect_type: str       # "good" ou nom du défaut
    label: int             # 0 = normal, 1 = défaut
    path: Path
    mask_path: Path | None


def list_category(root: Path, category: str) -> list[ImageRecord]:
    """Toutes les images originales d'une catégorie, triées de façon déterministe."""
    base = Path(root) / category
    if not base.is_dir():
        raise FileNotFoundError(f"Catégorie introuvable : {base}")
    records = []
    for split in ("train", "test"):
        split_dir = base / split
        if not split_dir.is_dir():
            continue
        for defect_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            for img in sorted(p for p in defect_dir.iterdir() if p.suffix.lower() in IMAGE_EXT):
                defect = defect_dir.name
                mask = None
                if split == "test" and defect != "good":
                    candidate = base / "ground_truth" / defect / f"{img.stem}_mask.png"
                    mask = candidate if candidate.exists() else None
                records.append(ImageRecord(
                    image_id=f"{split}/{defect}/{img.name}", category=category, source_split=split,
                    defect_type=defect, label=0 if defect == "good" else 1, path=img, mask_path=mask))
    return records


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb(path: Path, size: int) -> np.ndarray:
    """Image RGB uint8 (size, size, 3)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Image illisible : {path}")
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path: Path | None, size: int) -> np.ndarray:
    """Masque binaire (size, size) ; zéros pour une image normale."""
    if path is None:
        return np.zeros((size, size), dtype=bool)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Masque illisible : {path}")
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 127


# QR6 : décalages NON photométriques (ne touchent pas la lumière), pour situer les limites des méthodes.
BLUR_SIGMA = {1: 1.0, 2: 2.0, 3: 3.0}                 # flou gaussien, écart-type en pixels à 256 × 256
PERSPECTIVE_SHIFT = {1: 0.04, 2: 0.08, 3: 0.12}       # bords hauts rapprochés de cette fraction de la largeur
NON_PHOTOMETRIC = ("blur", "perspective")


def _perspective_matrix(w: int, h: int, severity: int) -> np.ndarray:
    d = PERSPECTIVE_SHIFT[int(severity)] * w
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[d, 0], [w - 1 - d, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.getPerspectiveTransform(src, dst)


def apply_geometry_mask(mask: np.ndarray, shift: str | None, severity: int | None) -> np.ndarray:
    """Masque de défaut déplacé comme l'image (perspective) ; inchangé pour la lumière et le flou."""
    if shift != "perspective":
        return mask
    h, w = mask.shape[:2]
    out = cv2.warpPerspective(mask.astype(np.uint8), _perspective_matrix(w, h, severity), (w, h),
                              flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out.astype(bool)


def apply_shift_rgb(rgb: np.ndarray, shift: str | None, severity: int | None) -> np.ndarray:
    """Applique un changement d'éclairage du membre 1 (qui travaille en BGR), ou un décalage non photométrique
    (flou, perspective) pour QR6."""
    if shift is None:
        return rgb
    if shift == "blur":
        return cv2.GaussianBlur(rgb, (0, 0), BLUR_SIGMA[int(severity)])
    if shift == "perspective":
        h, w = rgb.shape[:2]
        return cv2.warpPerspective(rgb, _perspective_matrix(w, h, severity), (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = _apply_shift_bgr(bgr, shift, int(severity))
    return cv2.cvtColor(np.asarray(out, dtype=np.uint8), cv2.COLOR_BGR2RGB)
