"""PatchCore et variantes B2 du protocole commun.

Un même extracteur (WideResNet50-2, couches layer2+layer3, voisinage 3x3, concaténation) sert à :

    vanilla        PatchCore de référence (BatchNorm ImageNet)
    instance_norm  B2 (c) : normalisation de chaque carte par image et par canal, banque construite pareil
    adabn          B2 (a) : banque construite avec les statistiques BatchNorm des images sources ;
                   sous un nouvel éclairage, ces statistiques sont réestimées sur les images d'ADAPTATION
    dua            DUA (Mirza et al., CVPR 2022), méthode d'adaptation récente de la littérature : même banque
                   qu'AdaBN, mais les statistiques sources sont mises à jour image par image sur les images
                   d'ADAPTATION, avec un momentum qui décroît et des copies augmentées de chaque image
    coral          B2 (b) : moyenne et covariance des patchs cibles (images d'ADAPTATION) ramenées sur
                   celles de TOUS les patchs sources de la banque (avant coreset)
    flatfield      B2 (d), exploratoire, ciblé ombrage : chaque image est divisée par sa version très floue
                   (correction de champ plat), banque construite pareil
    b1             B1 : banque construite sur les images de la banque + des copies à éclairage aléatoire,
                   coreset de MÊME taille que Vanilla (budget mémoire égal)
    b1_coral       B1 + B2 (b) : banque B1, puis alignement CORAL des patchs cibles sur les moments de la banque B1

Score d'une image = distance au plus proche voisin du patch le plus éloigné de la banque (PatchCore,
sans la repondération optionnelle d'anomalib). Carte = distances par patch, agrandies et lissées.
"""

import copy
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.protocol.b1 import FAMILIES, augment_images

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LAYER_INDEX = {"layer1": 1, "layer2": 2, "layer3": 3, "layer4": 4}
VARIANTS = ("vanilla", "instance_norm", "adabn", "coral", "flatfield", "b1", "b1_coral", "dua")
ALIGNMENT = {"vanilla": None, "instance_norm": "instance_norm", "adabn": "adabn", "coral": "coral",
             "flatfield": "flatfield", "b1": None, "b1_coral": "coral", "dua": "dua"}
NEEDS_ADAPTATION = {v for v, a in ALIGNMENT.items() if a in ("adabn", "coral", "dua")}
BN_ALIGN = ("adabn", "dua")          # variantes qui changent les statistiques BatchNorm du réseau


# ===================================================================== pré-traitement image
def flatfield(rgb: np.ndarray, sigma_ratio: float = 1 / 8) -> np.ndarray:
    """Correction de champ plat : retire les variations lentes d'éclairage (ombrage) en gardant le niveau moyen."""
    f = rgb.astype(np.float32) + 1.0
    sigma = max(1.0, rgb.shape[1] * sigma_ratio)
    low = cv2.GaussianBlur(f, (0, 0), sigma)
    out = f / low * low.mean(axis=(0, 1), keepdims=True) - 1.0
    return np.clip(out, 0, 255).astype(np.uint8)


# ===================================================================== extracteur
class FeatureExtractor:
    def __init__(self, backbone="wide_resnet50_2", layers=("layer2", "layer3"), pretrained=True,
                 device=None, image_size=256):
        import timm

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.layers = tuple(layers)
        self.image_size = image_size
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)              # initialisation déterministe si pretrained=False (tests)
            self.model = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                           out_indices=[LAYER_INDEX[l] for l in self.layers])
        self.model = self.model.to(self.device).eval()
        self.imagenet_bn = self.bn_state()
        self.weights_fingerprint = weights_fingerprint(self.model)

    # --- BatchNorm -----------------------------------------------------------------------
    def _bns(self):
        return [m for m in self.model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]

    def bn_state(self) -> list:
        return [(m.running_mean.clone(), m.running_var.clone()) for m in self._bns()]

    def set_bn_state(self, state: list) -> None:
        for m, (mean, var) in zip(self._bns(), state):
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)

    @torch.no_grad()
    def estimate_bn(self, images: list, batch_size: int = 16) -> list:
        """Réestime les statistiques BatchNorm (moyenne cumulative exacte) sur ces images, sans
        toucher aux poids, puis renvoie l'état obtenu (AdaBN)."""
        bns = self._bns()
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        for i in range(0, len(images), batch_size):
            self.model(self._to_tensor(images[i:i + batch_size]))
        for m in bns:
            m.eval()
        self.model.eval()
        return self.bn_state()

    @torch.no_grad()
    def dua_bn(self, start: list, images: list, n_aug: int = 16, m0: float = 0.1, decay: float = 0.94,
               m_min: float = 0.005, seed: int = 0) -> list:
        """DUA (Mirza et al., « The Norm Must Go On: Dynamic Unsupervised Domain Adaptation by Normalization »,
        CVPR 2022). Part des statistiques BatchNorm sources et les met à jour une image à la fois : la k-ième
        image (k = 0, 1, …) est passée en n_aug copies augmentées (retournements, petits recadrages), avec un
        momentum m_k = max(m_min, m0 × decay^k). Aucun poids n'est modifié. Valeurs de l'article : m0 = 0,1,
        decay = 0,94, m_min = 0,005 ; l'article utilise 64 copies, ici 16 pour le coût."""
        self.set_bn_state(start)
        bns = self._bns()
        g = torch.Generator(device="cpu").manual_seed(seed)
        for k, img in enumerate(images):
            x = self._to_tensor([img]).repeat(n_aug, 1, 1, 1)
            flip_h = torch.rand(n_aug, generator=g) < 0.5
            flip_v = torch.rand(n_aug, generator=g) < 0.5
            x[flip_h] = x[flip_h].flip(-1)
            x[flip_v] = x[flip_v].flip(-2)
            s = self.image_size
            crops = []
            for i in range(n_aug):
                c = int(s * (0.85 + 0.15 * torch.rand(1, generator=g).item()))
                t = int(torch.randint(0, s - c + 1, (1,), generator=g)); l = int(torch.randint(0, s - c + 1, (1,), generator=g))
                crops.append(F.interpolate(x[i:i + 1, :, t:t + c, l:l + c], size=(s, s), mode="bilinear", align_corners=False))
            x = torch.cat(crops)
            m = max(m_min, m0 * decay ** k)
            for b in bns:
                b.momentum = m
                b.train()
            self.model(x)
        for b in bns:
            b.momentum = 0.1
            b.eval()
        self.model.eval()
        return self.bn_state()

    # --- caractéristiques ---------------------------------------------------------------------
    def _to_tensor(self, images: list) -> torch.Tensor:
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return (x - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)

    @torch.no_grad()
    def channel_stats(self, images: list, batch_size: int = 16) -> list:
        """QR1 : moyenne et écart-type de chaque canal de chaque couche (caractéristiques brutes du réseau,
        BatchNorm ImageNet), sur ces images. -> [(moyenne (C,), écart-type (C,)) par couche]."""
        self.set_bn_state(self.imagenet_bn)
        sums = None
        n = 0
        for i in range(0, len(images), batch_size):
            feats = self.model(self._to_tensor(images[i:i + batch_size]))
            cur = [(f.double().sum(dim=(0, 2, 3)), (f.double() ** 2).sum(dim=(0, 2, 3)), f.shape[0] * f.shape[2] * f.shape[3])
                   for f in feats]
            sums = cur if sums is None else [(a + c, b + d, m + k) for (a, b, m), (c, d, k) in zip(sums, cur)]
        out = []
        for s, ss, m in sums:
            mean = s / m
            out.append((mean.float().cpu(), torch.sqrt(torch.clamp(ss / m - mean ** 2, min=1e-12)).float().cpu()))
        return out

    @torch.no_grad()
    def embed(self, images: list, instance_norm: bool = False) -> torch.Tensor:
        """images RGB uint8 -> caractéristiques (B, H, W, C)."""
        feats = self.model(self._to_tensor(images))
        if instance_norm:
            feats = [(f - f.mean(dim=(-2, -1), keepdim=True)) / (f.std(dim=(-2, -1), keepdim=True, unbiased=False) + 1e-5)
                     for f in feats]
        feats = [F.avg_pool2d(f, kernel_size=3, stride=1, padding=1) for f in feats]
        h, w = feats[0].shape[-2:]
        feats = [feats[0]] + [F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False) for f in feats[1:]]
        return torch.cat(feats, dim=1).permute(0, 2, 3, 1).contiguous()


def weights_fingerprint(model: nn.Module) -> str:
    """Empreinte SHA-256 des poids du réseau : l'application vérifie qu'elle utilise exactement les mêmes
    poids que les expériences (sinon les scores ne seraient plus comparables)."""
    import hashlib
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        if t.dtype.is_floating_point and "running" not in name:
            h.update(name.encode())
            h.update(t.detach().float().cpu().numpy().round(6).tobytes())
    return h.hexdigest()


# ===================================================================== banque mémoire
def greedy_coreset(features: torch.Tensor, ratio: float, proj_dim: int = 128, seed: int = 0,
                   k: int | None = None) -> torch.Tensor:
    """Coreset k-center glouton (PatchCore) sur une projection aléatoire, calculé sur le même appareil.
    `k` fixe directement le nombre de patchs gardés (budget égal pour B1), sinon k = ratio × n."""
    n = features.shape[0]
    k = max(1, int(n * ratio)) if k is None else max(1, int(k))
    if k >= n:
        return features
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(features.shape[1], proj_dim, generator=g).to(features.device)
    z = features @ proj
    idx = torch.empty(k, dtype=torch.long, device=features.device)
    idx[0] = int(torch.randint(0, n, (1,), generator=g))
    min_d = torch.cdist(z, z[idx[0]].unsqueeze(0)).squeeze(1)
    for i in range(1, k):
        idx[i] = torch.argmax(min_d)
        min_d = torch.minimum(min_d, torch.cdist(z, z[idx[i]].unsqueeze(0)).squeeze(1))
    return features[idx]


def nearest_distance(patches: torch.Tensor, bank: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    out = []
    for i in range(0, patches.shape[0], chunk):
        out.append(torch.cdist(patches[i:i + chunk], bank).min(dim=1).values)
    return torch.cat(out)


@dataclass
class CoralStats:
    mean: torch.Tensor
    cov: torch.Tensor


def patch_moments(chunks) -> CoralStats:
    """Moyenne et covariance de patchs fournis par morceaux (évite de tout garder en mémoire)."""
    n, s, ss = 0, None, None
    for p in chunks:
        p = p.double()
        s = p.sum(0) if s is None else s + p.sum(0)
        ss = p.T @ p if ss is None else ss + p.T @ p
        n += p.shape[0]
    mean = s / n
    cov = (ss - n * torch.outer(mean, mean)) / max(1, n - 1)
    return CoralStats(mean=mean.float(), cov=cov.float())


def coral_map(source: CoralStats, target: CoralStats, reg: float):
    """Transformation affine x -> (x - mu_t) A + mu_s avec A = Ct^-1/2 Cs^1/2 (CORAL)."""
    d = source.cov.shape[0]
    eye = torch.eye(d, device=source.cov.device, dtype=torch.float64)

    def msqrt(c, inv):
        w, v = torch.linalg.eigh(c.double() + reg * eye)
        w = torch.clamp(w, min=1e-8)
        return (v * (w ** (-0.5 if inv else 0.5))) @ v.T

    a = (msqrt(target.cov, True) @ msqrt(source.cov, False)).float()
    return target.mean, a, source.mean


# ===================================================================== modèle
@dataclass
class PatchCoreModel:
    """Une variante PatchCore prête à scorer. `adapt()` règle l'état cible (B2) ; `adapt(None)`
    remet l'état source (utilisé pour le seuil « source » de B2 seul)."""
    variant: str
    extractor: FeatureExtractor
    coreset_ratio: float = 0.1
    proj_dim: int = 128
    seed: int = 0
    map_sigma: float = 4.0
    coral_reg: float = 0.01
    b1_copies: int = 2
    b1_families: tuple = FAMILIES
    bank: torch.Tensor | None = None
    source_bn: list | None = None
    target_bn: list | None = None
    source_moments: CoralStats | None = None
    coral: tuple | None = None
    fit_seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Variante inconnue : {self.variant} (attendu : {VARIANTS})")

    @property
    def align(self):
        """Alignement B2 utilisé par cette variante (None, instance_norm, adabn, coral, flatfield)."""
        return ALIGNMENT[self.variant]

    @property
    def uses_b1(self) -> bool:
        return self.variant.startswith("b1")

    # --- préparation -------------------------------------------------------------------------
    def _prep(self, images):
        return [flatfield(im) for im in images] if self.align == "flatfield" else list(images)

    def _embed(self, images):
        return self.extractor.embed(self._prep(images), instance_norm=self.align == "instance_norm")

    def fit(self, bank_images: list, batch_size: int = 16, shared_bank: "PatchCoreModel | None" = None):
        t0 = time.perf_counter()
        ex = self.extractor
        if self.align in BN_ALIGN:
            self.source_bn = ex.estimate_bn(self._prep(bank_images), batch_size)
        else:
            ex.set_bn_state(ex.imagenet_bn)
        if self.variant == "coral" and shared_bank is not None and shared_bank.variant == "vanilla":
            self.bank = shared_bank.bank                       # même banque que Vanilla
            chunks = (self._embed(bank_images[i:i + batch_size]).flatten(0, 2)
                      for i in range(0, len(bank_images), batch_size))
            self.source_moments = patch_moments(chunks)
        else:
            pool = list(bank_images)
            if self.uses_b1:
                pool += augment_images(bank_images, self.b1_copies, self.b1_families, self.seed + 7919)
            patches = torch.cat([self._embed(pool[i:i + batch_size]).flatten(0, 2)
                                 for i in range(0, len(pool), batch_size)])
            if self.align == "coral":
                self.source_moments = patch_moments([patches])
            # Budget égal : B1 garde autant de patchs que Vanilla (ratio appliqué aux seules images originales).
            per_image = patches.shape[0] // len(pool)
            k = int(per_image * len(bank_images) * self.coreset_ratio) if self.uses_b1 else None
            self.extra["pool_patches"] = int(patches.shape[0])
            self.bank = greedy_coreset(patches, self.coreset_ratio, self.proj_dim, self.seed, k=k)
            del patches
        self.fit_seconds = time.perf_counter() - t0
        return self

    def adapt(self, adapt_images: list | None, batch_size: int = 16):
        """Règle l'état cible de B2 à partir d'images normales d'ADAPTATION (None = état source)."""
        ex = self.extractor
        if self.align == "adabn":
            self.target_bn = self.source_bn if adapt_images is None else ex.estimate_bn(self._prep(adapt_images), batch_size)
        elif self.align == "dua":
            self.target_bn = self.source_bn if adapt_images is None else ex.dua_bn(self.source_bn, self._prep(adapt_images), seed=self.seed)
        elif self.align == "coral":
            if adapt_images is None:
                self.coral = None
            else:
                ex.set_bn_state(ex.imagenet_bn)
                chunks = (self._embed(adapt_images[i:i + batch_size]).flatten(0, 2)
                          for i in range(0, len(adapt_images), batch_size))
                self.coral = coral_map(self.source_moments, patch_moments(chunks), self.coral_reg)
        return self

    # --- score ---------------------------------------------------------------------------------
    @torch.no_grad()
    def score(self, images: list, batch_size: int = 8, with_maps: bool = True):
        """-> (scores (N,), cartes (N, S, S) ou None)."""
        ex = self.extractor
        if self.align in BN_ALIGN:
            ex.set_bn_state(self.target_bn if self.target_bn is not None else self.source_bn)
        else:
            ex.set_bn_state(ex.imagenet_bn)
        scores, maps = [], []
        size = ex.image_size
        for i in range(0, len(images), batch_size):
            f = self._embed(images[i:i + batch_size])
            b, h, w, c = f.shape
            p = f.reshape(-1, c)
            if self.align == "coral" and self.coral is not None:
                mu_t, a, mu_s = self.coral
                p = (p - mu_t) @ a + mu_s
            d = nearest_distance(p, self.bank).reshape(b, h, w)
            scores.append(d.flatten(1).max(dim=1).values.cpu())
            if with_maps:
                m = F.interpolate(d.unsqueeze(1), size=(size, size), mode="bilinear", align_corners=False)
                maps.append(_gaussian(m, self.map_sigma).squeeze(1).cpu())
        s = torch.cat(scores).numpy().astype(np.float64)
        return s, (torch.cat(maps).numpy() if with_maps else None)

    def bank_megabytes(self) -> float:
        return float(self.bank.numel() * self.bank.element_size() / 2**20) if self.bank is not None else 0.0


def _gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    r = int(round(3 * sigma))
    k = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def model_kwargs(cfg: dict, seed: int) -> dict:
    pc, b1 = cfg["patchcore"], cfg.get("b1", {})
    return dict(coreset_ratio=pc["coreset_ratio"], proj_dim=pc.get("coreset_projection_dim", 128), seed=seed,
                map_sigma=pc.get("map_sigma", 4), coral_reg=cfg.get("b2", {}).get("coral_reg", 0.01),
                b1_copies=b1.get("copies", 2), b1_families=tuple(b1.get("families", FAMILIES)))


def build_models(cfg: dict, variants, bank_images: list, seed: int, device=None, extractor=None):
    """Construit Vanilla + les variantes demandées (B2, B1). AdaBN a son propre extracteur (état BatchNorm
    différent) ; les autres partagent le même ; CORAL partage la banque de Vanilla."""
    pc = cfg["patchcore"]
    torch.manual_seed(seed)
    shared = extractor or FeatureExtractor(pc["backbone"], pc["layers"], pc.get("pretrained", True), device,
                                           cfg["data"]["image_size"])
    models = {}
    for v in ["vanilla"] + [v for v in variants if v != "vanilla"]:
        ex = copy.deepcopy(shared) if ALIGNMENT[v] in BN_ALIGN else shared
        m = PatchCoreModel(v, ex, **model_kwargs(cfg, seed))
        m.fit(bank_images, shared_bank=models.get("vanilla"))
        models[v] = m
    return models
