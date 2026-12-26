"""Métriques du protocole : décision image, intervalles, AU-PRO.

Toutes les fonctions prennent des tableaux par image, pour que chaque chiffre publié puisse être
recalculé à partir des CSV de scores (results/protocol/scores.csv.gz).
"""

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


# --------------------------------------------------------------------- décision image
@dataclass
class Confusion:
    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def n_defect(self):
        return self.tp + self.fn

    @property
    def n_normal(self):
        return self.fp + self.tn

    @property
    def recall(self):            # défauts détectés / défauts
        return self.tp / self.n_defect if self.n_defect else float("nan")

    @property
    def fpr(self):               # fausses alertes / pièces saines
        return self.fp / self.n_normal if self.n_normal else float("nan")

    @property
    def precision(self):
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else float("nan")

    @property
    def f1(self):
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else float("nan")

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(recall=self.recall, fpr=self.fpr, precision=self.precision, f1=self.f1,
                 missed_defects=self.fn, false_alarms=self.fp)
        return d


def confusion(labels, scores, threshold: float) -> Confusion:
    """Décision : défaut si score > seuil (inégalité stricte, comme l'application)."""
    y = np.asarray(labels).astype(bool)
    pred = np.asarray(scores, dtype=float) > threshold
    return Confusion(tp=int((pred & y).sum()), fp=int((pred & ~y).sum()),
                     tn=int((~pred & ~y).sum()), fn=int((~pred & y).sum()))


def auroc(labels, scores) -> float:
    y = np.asarray(labels)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, scores))


def average_precision(labels, scores) -> float:
    """AP (aire sous la courbe précision-rappel), indépendante du seuil."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(labels)
    if y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, scores))


def fpr_at_recall(labels, scores, recall: float = 0.9) -> float:
    """Diagnostic « à rappel comparable » : FPR obtenu avec le seuil le plus haut qui détecte au moins
    `recall` des défauts (seuil choisi sur les données évaluées, comme l'AUROC : jamais une décision)."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    if y.all() or not y.any():
        return float("nan")
    d = np.sort(s[y])[::-1]
    k = int(np.ceil(recall * len(d)))
    thr = d[k - 1] - 1e-12                       # détecte exactement les k défauts les mieux classés (au moins)
    return float((s[~y] > thr).mean())


def oracle_f1(labels, scores) -> float:
    """F1 au meilleur seuil choisi SUR les données évaluées : borne haute de diagnostic (QR2),
    jamais utilisable en pratique."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=float)
    best = 0.0
    for t in np.unique(s):
        best = max(best, confusion(y, s, t - 1e-12).f1)
    return float(best)


# --------------------------------------------------------------------- intervalles
def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Intervalle de Wilson pour une proportion k/n (rappel, FPR)."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = _z(confidence)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap(groups: list[dict], statistic, n_boot: int = 2000, confidence: float = 0.95, seed: int = 0):
    """Intervalle bootstrap APPARIÉ d'une différence entre méthodes.

    groups : une entrée par bloc indépendant (ex. graine × catégorie × condition), contenant des
    tableaux alignés image par image (mêmes images pour toutes les méthodes). Chaque tirage
    rééchantillonne les images DANS chaque bloc, séparément parmi les normales et les défauts, puis
    applique `statistic(groups_rééchantillonnés) -> float`.
    Renvoie (valeur observée, borne basse, borne haute).
    """
    rng = np.random.default_rng(seed)
    observed = statistic(groups)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        resampled = []
        for g in groups:
            labels = np.asarray(g["labels"])
            idx = np.concatenate([rng.choice(np.flatnonzero(labels == c), size=(labels == c).sum(), replace=True)
                                  for c in (0, 1) if (labels == c).any()])
            resampled.append({k: (np.asarray(v)[idx] if _is_per_image(v, labels) else v) for k, v in g.items()})
        stats[b] = statistic(resampled)
    lo, hi = np.nanpercentile(stats, [(1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100])
    return float(observed), float(lo), float(hi)


def _is_per_image(v, labels) -> bool:
    return isinstance(v, (list, np.ndarray)) and len(v) == len(labels)


def _z(confidence: float) -> float:
    from scipy.stats import norm
    return float(norm.ppf(1 - (1 - confidence) / 2))


# --------------------------------------------------------------------- localisation
def au_pro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, n_thresholds: int = 300) -> float:
    """Aire sous la courbe PRO jusqu'à un FPR pixel de `fpr_limit`, normalisée dans [0, 1].

    masks : (N, H, W) booléens ; maps : (N, H, W) scores. Le chevauchement PRO est calculé par
    région connexe de défaut (comme MVTec AD), puis moyenné sur toutes les régions.
    """
    masks = np.asarray(masks, dtype=bool)
    maps = np.asarray(maps, dtype=np.float32)
    normal_scores = np.sort(maps[~masks])
    if normal_scores.size == 0 or not masks.any():
        return float("nan")
    regions = []
    for m, a in zip(masks, maps):
        lab, n = ndimage.label(m)
        for r in range(1, n + 1):
            regions.append(np.sort(a[lab == r]))
    # seuils : quantiles des pixels normaux couvrant FPR de 0 à fpr_limit (et un peu au-delà)
    fpr_grid = np.linspace(0.0, min(1.0, fpr_limit * 1.05), n_thresholds)
    thresholds = np.quantile(normal_scores, 1 - fpr_grid)
    fprs = 1 - np.searchsorted(normal_scores, thresholds, side="right") / normal_scores.size
    pros = np.array([np.mean([1 - np.searchsorted(reg, t, side="right") / reg.size for reg in regions])
                     for t in thresholds])
    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]
    keep = fprs <= fpr_limit
    x = np.concatenate([fprs[keep], [fpr_limit]])
    y = np.concatenate([pros[keep], [np.interp(fpr_limit, fprs, pros)]])
    return float(np.trapezoid(y, x) / fpr_limit) if hasattr(np, "trapezoid") else float(np.trapz(y, x) / fpr_limit)


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    m = np.asarray(masks, dtype=bool).ravel()
    if m.all() or not m.any():
        return float("nan")
    return float(roc_auc_score(m, np.asarray(maps, dtype=np.float32).ravel()))
