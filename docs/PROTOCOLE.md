# Protocole commun d'évaluation

Ce document décrit comment Vanilla PatchCore, B3, B2 et B2+B3 sont réévalués **sur les mêmes
images, avec le même extracteur et le même calcul de seuil et de métriques**. Tous les réglages
sont dans [`configs/protocol.yaml`](../configs/protocol.yaml) ; le code est dans
[`src/protocol/`](../src/protocol).

## 1. Partitions figées avant toute augmentation

Les partitions sont faites **par image d'origine**, avant toute transformation de lumière. Une
même image ne peut donc jamais se retrouver, sous deux éclairages différents, dans deux rôles.

| Rôle | Source MVTec | Part | Sert à |
|---|---|---|---|
| `bank` | `train/good` | 60 % | Mémoire de patchs de PatchCore (coreset 10 %) |
| `adapt` | `train/good` | 20 % | Statistiques cibles de B2 (AdaBN, CORAL), sans étiquette |
| `calibration` | `train/good` | 20 % | Limite de décision B3 (images normales uniquement) |
| `validation` | `test` | 30 % | Choix de la méthode, **seul** endroit où l'on compare les méthodes |
| `test` | `test` | 70 % | Résultats finaux, consulté une seule fois |

- Le découpage `test` → `validation`/`test` est stratifié par type de défaut (et `good`).
- Trois graines (42, 123, 456) donnent trois partitions différentes. La graine change à la fois
  la partition et le coreset ; les écarts-types entre graines mélangent donc ces deux sources.
- Chaque fichier est identifié par son **SHA-256** ; `manifest.json` donne une empreinte par
  partition. `python -m src.protocol.splits --verify` relit les fichiers et échoue si une image
  apparaît dans deux rôles ou si un fichier a changé.
- Taille de calibration : environ 44 (metal_nut), 64 (screw) et 43 (transistor) images, au-dessus
  du minimum de 19 images qu'exige α = 5 % et des 9 qu'exige α = 10 %.

```bash
python -m src.protocol.splits                # écrit data/splits/seed_<s>/<catégorie>.csv
python -m src.protocol.splits --verify       # contrôle disjonction + empreintes
```

## 2. Éclairages

Les 5 transformations du membre 1 (`src/augmentation/lighting_shifts.py`) × 3 intensités, plus
la lumière d'origine : 16 conditions. Elles sont appliquées **à la volée, après le
redimensionnement à 256 px**, de façon déterministe. Les images de `bank` ne sont jamais
transformées. Toutes les images sont en 256 px : on ne mélange plus 224 et 256 px.

## 3. Un seul extracteur, quatre variantes

PatchCore : WideResNet50-2 (poids torchvision `wide_resnet50_2.tv_in1k`, comme PatchCore et
anomalib), couches 2 et 3, moyenne 3×3, coreset glouton à 10 % (projection aléatoire 128),
score image = distance maximale au plus proche voisin, carte lissée (σ = 4).

| Variante | Ce qui change | Adaptation |
|---|---|---|
| `vanilla` | rien | aucune |
| `instance_norm` | normalisation par instance des caractéristiques | aucune |
| `adabn` | la mémoire est construite avec des statistiques de BatchNorm **estimées sur les images de `bank`** ; sous une nouvelle lumière, ces statistiques sont réestimées sur `adapt` | `adapt` éclairé |
| `coral` | les patchs cibles sont recolorés vers les moments source (moyenne, covariance) **de tous les patchs de `bank`, avant coreset** | `adapt` éclairé |
| `flatfield` | image divisée par sa version très floutée (exploratoire, pensé pour l'ombrage) | aucune |

Différences avec la première version de B2 (`src/methods/b2_feature_alignment.py`) : AdaBN y
construisait la mémoire avec les statistiques ImageNet et réestimait des statistiques MVTec sous
la lumière cible, ce qui mélange changement de domaine et changement de lumière. CORAL y prenait
le coreset comme source, qui ne représente pas la distribution des patchs normaux.

## 4. Méthodes comparées et décision

Pour chaque variante `X` : `B2-X` garde la limite apprise sous la lumière d'origine, `B2-X+B3`
recalcule la limite sous la lumière cible. `Vanilla` et `B3` utilisent le même modèle Vanilla.

Limite B3 (calibration conforme scindée) : avec `n` scores de calibration normaux,
`k = ⌈(n+1)(1−α)⌉`, limite = k-ième plus petit score ; décision « anomalie » si score > limite.
α = 0,10. Sans changement de lumière, cela garantit un taux de fausses alertes ≤ α en moyenne.

**Choix de la méthode, fixé avant de regarder le test** : sur la validation, sous éclairage
modifié, la méthode de F1 moyen maximal parmi celles dont le FPR moyen est ≤ α + 0,05.
L'« Oracle » (meilleure limite a posteriori sur le test) n'est qu'un diagnostic, jamais choisi.

## 5. Métriques et intervalles

- Image : **rappel** et **FPR toujours ensemble**, précision, F1, AUROC, F1 oracle (diagnostic).
- Pixel : **AU-PRO** jusqu'à un FPR pixel de 30 % (par région connexe), AUROC pixel.
- Moyenne par (catégorie, éclairage), puis par graine, puis moyenne ± écart-type sur 3 graines.
- Intervalles à 95 % : bootstrap **apparié** (2000 tirages) qui rééchantillonne les mêmes images
  pour toutes les méthodes, normales et défauts séparément, limites fixes. Écarts appariés entre
  la méthode retenue, B3 et Vanilla.
- QR4 : effet de `n` (5, 10, 20, 30, 40) sur la limite B3, 50 tirages par taille.
- QR5 : latence p50/p95 par image (5 passages d'échauffement, 30 mesures), taille de la mémoire.
- Un exemple est recalculé à la main dans le rapport (limite, VP, FP, VN, FN, rappel, F1).

## 6. Lancer

Le notebook [`notebooks/protocole_kaggle.ipynb`](../notebooks/protocole_kaggle.ipynb) fait tout
sur Kaggle (GPU + Internet + dataset MVTec AD) : partitions, expériences, analyse, archives.

```bash
pip install -r requirements-protocol.txt
python -m src.protocol.splits --verify
python -m src.protocol.run_protocol --artifacts          # --quick : graine 42, intensité 3
python -m src.protocol.analyze_protocol                  # → results/protocol/summary/REPORT.md
```

Sorties : `scores.csv.gz` (un score par image, méthode et éclairage), `pixel_metrics.csv`,
`costs.csv`, `run_info.json` (configuration, empreintes, versions, commit, GPU) et, dans
`summary/`, les tableaux, les figures, `study_summary.json` (lu par l'interface) et `REPORT.md`.

## 7. Garde-fous testés (`tests/protocol/`)

Sur un faux MVTec généré : partitions disjointes et reproductibles, empreintes stables, mêmes
images pour toutes les méthodes, Vanilla et B3 de même AUROC (même modèle), limite Vanilla prise
sur la calibration source, comptes recalculables, sélection qui ne lit jamais le test, et
**l'application en mode `protocol` qui retrouve exactement les scores et les limites de
l'expérience**.
