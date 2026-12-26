# LightShift-PatchCore

Détection d'anomalies industrielles (PatchCore, MVTec AD) **robuste aux changements d'éclairage**.
Groupe EQ09 — Tourabi Radwa, Wissal Cheikh, Salma Bouziane Ouaritini — module ML, S9.

Sous une nouvelle lumière, PatchCore voit des pièces saines comme suspectes : le score monte,
la limite apprise sous l'ancienne lumière ne convient plus, et les fausses alertes explosent.
Le projet compare deux leviers et leur combinaison :

- **B3** : garder le modèle et recalculer la limite pour la nouvelle lumière, à partir de
  quelques pièces saines (calibration conforme) ;
- **B2** : aligner les caractéristiques pour que le score dérive moins (Instance Norm, AdaBN,
  CORAL, Flat-field) ;
- **B2+B3** : les deux.

![Démo : une pièce saine déclenche une fausse alerte sous lumière jaune, puis passe après recalibration](docs/images/demo.gif)

## Statut

| Partie | État |
|---|---|
| Baseline exploratoire (anomalib, 45 configurations) | Fait — [`docs/BASELINE.md`](docs/BASELINE.md). Ses F1 ne sont pas indépendants : la validation anomalib utilisait le test |
| Protocole commun (partitions figées, mêmes images pour toutes les méthodes) | Code et tests prêts — [`docs/PROTOCOLE.md`](docs/PROTOCOLE.md) |
| Réévaluation Vanilla, B3, B2, B2+B3 sur MVTec AD (3 graines) | **À lancer sur GPU** avec [`notebooks/protocole_kaggle.ipynb`](notebooks/protocole_kaggle.ipynb) |
| Application (API + interface) branchée sur les modèles de l'étude | Prête — [`app/README.md`](app/README.md) |
| Réponses aux retours de l'évaluation | [`docs/REPONSES_EVALUATION.md`](docs/REPONSES_EVALUATION.md) |

## Résultats

Les résultats du protocole commun seront écrits ici à partir de
`results/protocol/summary/REPORT.md` après l'exécution du notebook. Ils comprendront, sur le
test et sous éclairage modifié : rappel **et** taux de fausses alertes (FPR), F1, AUROC,
AU-PRO, avec moyenne ± écart-type sur 3 graines et intervalles bootstrap appariés à 95 %, la
méthode retenue sur la validation, l'écart avec B3 et avec Vanilla, les échecs sous ombrage
par type de défaut et par intensité, l'effet du nombre d'images de calibration (QR4) et les
coûts (latence p50/p95, mémoire).

Référence historique (baseline anomalib, seuils non indépendants) : AUROC image moyenne
0,951 sous ombrage et 0,951 sous température de couleur, contre 0,983 sous variation de
luminosité ; `screw` est la catégorie la plus touchée. Détails dans [`docs/BASELINE.md`](docs/BASELINE.md).

## Protocole en bref

1. **Partitions figées avant augmentation**, par image d'origine : `train/good` → mémoire 60 % /
   adaptation 20 % / calibration 20 % ; `test` → validation 30 % / test 70 % (stratifié par défaut).
   SHA-256 par fichier, manifeste, vérification automatique qu'aucune image n'a deux rôles.
2. **Même modèle pour tous** : WRN50-2 (couches 2 et 3), 256 px, coreset 10 %.
3. **15 éclairages** (5 transformations × 3 intensités) appliqués après redimensionnement, plus la lumière d'origine.
4. **Limite conforme** avec α = 0,10 sur 43 à 64 images normales de calibration (minimum 9 pour α = 10 %, 19 pour α = 5 %).
5. **Choix de la méthode sur la validation**, par une règle écrite avant : meilleur F1 parmi les méthodes dont le FPR ≤ α + 0,05. Le test n'est lu qu'à la fin.

## Lancer

```bash
# Application, mode démo (aucun GPU, aucun dataset)
pip install -r requirements-app.txt
python -m uvicorn app.api.main:app          # http://localhost:8000

# Protocole commun (GPU conseillé ; le notebook Kaggle fait tout)
pip install -r requirements-protocol.txt
python -m src.protocol.splits --verify
python -m src.protocol.run_protocol --artifacts
python -m src.protocol.analyze_protocol

# Application sur les modèles de l'étude
MODEL_BACKEND=protocol MVTEC_ROOT=data/raw/mvtec_anomaly_detection python -m uvicorn app.api.main:app

# Tests (les tests du protocole sont ignorés si torch n'est pas installé)
python -m pytest -q
```

Docker : `docker compose up --build` (démo) ; `INSTALL_PROTOCOL=true MODEL_BACKEND=protocol docker compose up --build` pour les modèles de l'étude.
Sans rien installer : bouton **Code → Codespaces** sur GitHub.

## L'interface

Un banc d'inspection : on pose une pièce (ou on glisse une photo), on change la lumière de
l'atelier et on lit le verdict. Les **trois méthodes sont comparées sur la même pièce**
(modèle d'origine, B3, LightShift), la **vue de dérive** montre score ÷ limite pour les 15
lumières, et la section **« Ce que montre l'étude »** affiche les vrais résultats du protocole
(rien tant qu'ils n'existent pas).

| | |
|---|---|
| ![Les trois méthodes sur la même pièce](docs/images/04-comparaison-cote-a-cote.jpg) | ![Vue de dérive](docs/images/05-derive-des-scores.jpg) |

## Organisation du dépôt

```text
configs/protocol.yaml        réglages du protocole commun
src/augmentation/            transformations de lumière (membre 1)
src/methods/                 premières versions de B2/B3 (membre 2)
src/protocol/                protocole commun : partitions, PatchCore, B2/B3, métriques, rapport
notebooks/protocole_kaggle.ipynb   exécution complète sur Kaggle
app/                         API FastAPI + interface web (membre 3)
tests/                       tests de l'application et du protocole
docs/                        protocole, réponses à l'évaluation, baseline, contrat d'API
```

## Limites

Trois catégories d'objets, aucune texture ; éclairages synthétiques ; les graines font varier à
la fois le découpage et le coreset ; les 15 éclairages réutilisent les mêmes images d'origine.

## Références

- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- Bergmann et al., *MVTec AD*, CVPR 2019.
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction*, 2021.
- Li et al., *Revisiting Batch Normalization for Practical Domain Adaptation* (AdaBN), 2016.
- Sun & Saenko, *Deep CORAL*, ECCV 2016.
