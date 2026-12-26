"""B1 : banque mémoire invariante à l'éclairage, à budget de coreset constant.

La banque est construite sur les images normales de la BANQUE et sur des copies de ces mêmes images
transformées par des augmentations photométriques aléatoires. Le coreset garde ensuite EXACTEMENT
autant de patchs que la banque Vanilla (même ratio appliqué au nombre de patchs des seules images
originales) : la comparaison avec Vanilla se fait à mémoire égale, comme l'exige le sujet.

Les augmentations couvrent les 5 familles d'éclairage avec des paramètres CONTINUS tirés au hasard
(et un ombrage dans une direction quelconque), et non les 15 conditions exactes du test. Elles restent
proches des conditions évaluées : l'ablation « sans la famille testée » (ablations.py) mesure ce que
B1 apporte sur une famille d'éclairage qu'il n'a jamais vue.
"""

import numpy as np

FAMILIES = ("brightness", "contrast", "gamma", "color_temperature", "shading")


def random_photometric(rgb: np.ndarray, family: str, rng: np.random.Generator) -> np.ndarray:
    """Applique une transformation photométrique de la famille donnée, à paramètre aléatoire (RGB uint8)."""
    x = rgb.astype(np.float32) / 255.0
    if family == "brightness":
        x = x * rng.uniform(0.35, 1.0)
    elif family == "contrast":
        x = (x - 0.5) * rng.uniform(0.35, 1.0) + 0.5
    elif family == "gamma":
        x = np.power(np.clip(x, 0, 1), float(np.exp(rng.uniform(np.log(0.6), np.log(2.2)))))
    elif family == "color_temperature":
        red = rng.uniform(0.75, 1.35)                 # lumière froide (< 1) ou chaude (> 1)
        x = x * np.array([red, 1.0, 2.0 - red], dtype=np.float32)
    elif family == "shading":
        h, w = x.shape[:2]
        angle = rng.uniform(0, 2 * np.pi)
        strength = rng.uniform(0.1, 0.65)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = (xx - w / 2) * np.cos(angle) + (yy - h / 2) * np.sin(angle)
        t = (t - t.min()) / max(1e-6, float(t.max() - t.min()))
        x = x * (1.0 - strength + strength * t)[:, :, None]
    else:
        raise ValueError(f"Famille d'augmentation inconnue : {family} (attendu : {FAMILIES})")
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def augment_images(images: list, copies: int, families, seed: int) -> list:
    """-> `copies` versions augmentées de chaque image (famille tirée au hasard parmi `families`)."""
    families = tuple(families)
    if not families or copies <= 0:
        return []
    rng = np.random.default_rng(seed)
    out = []
    for im in images:
        for _ in range(copies):
            out.append(random_photometric(im, families[rng.integers(len(families))], rng))
    return out
