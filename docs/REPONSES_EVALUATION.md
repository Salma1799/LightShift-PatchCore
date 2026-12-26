# Réponses aux retours de l'évaluation (EQ09)

Chaque remarque du tableau d'évaluation, ce qui a été changé, et où le vérifier.
Les chiffres finaux viennent de `results/protocol/summary/REPORT.md`, produit par le notebook
`notebooks/protocole_kaggle.ipynb` ; ce document ne contient aucun résultat inventé.

> **Statut** : protocole, code, tests et interface prêts. Les résultats chiffrés sur MVTec AD
> seront ajoutés après l'exécution du notebook sur GPU (Kaggle).

## Remarques sur la version rendue

| Remarque | Réponse | Où |
|---|---|---|
| La validation anomalib utilisait le même ensemble que le test pour fixer les seuils | Les seuils ne viennent plus d'anomalib. La limite source est calculée sur la partition `calibration` (images normales de `train/good`), qui n'a aucune image en commun avec le test. La disjonction est vérifiée par empreinte SHA-256 | `src/protocol/splits.py`, `--verify` |
| Recalibrer sur des images normales distinctes | B3 = calibration conforme sur la partition `calibration`, éclairée comme la condition cible. Jamais d'image de test dans le calcul | `src/protocol/conformal.py`, `docs/PROTOCOLE.md` §4 |
| Fournir la version B3 et ses résultats (le README ne décrit que la baseline) | B3 est évalué sur toutes les conditions, avec rappel, FPR, F1 et intervalles ; il est aussi une méthode de l'interface (même modèle, limite recalculée) | `REPORT.md` §2–3, `/study`, bouton « B3 » |
| F1 historique non indépendant | Il est conservé uniquement comme référence historique, signalé comme tel. Les F1 du protocole sont calculés sur un test jamais utilisé pour fixer une limite ni choisir une méthode | `docs/BASELINE.md`, `REPORT.md` |
| Seulement 3 catégories d'objets | Gardé (contrainte du sujet) et écrit dans les limites. Le code accepte d'autres catégories via `configs/protocol.yaml` | `REPORT.md` « Limites » |
| Répétitions, intervalles et résultats B3 à expliciter | 3 graines (42, 123, 456), moyenne ± écart-type, bootstrap apparié à 95 % (2000 tirages) sur les mêmes images pour toutes les méthodes | `REPORT.md` §2–4 |

## Prochaines étapes demandées

**1. Figer des ensembles distincts pour la mémoire, la validation, la calibration et le test,
avant l'augmentation.** Fait : `bank` / `adapt` / `calibration` (depuis `train/good`) et
`validation` / `test` (depuis `test`, stratifié par défaut), par image d'origine, avant toute
transformation, pour chaque graine, avec manifeste et empreintes. Voir `docs/PROTOCOLE.md` §1.

**2. Réévaluer Vanilla, B3, B2 et B2+B3 avec un protocole commun.** Fait dans le code : un seul
extracteur (WRN50-2, 256 px), un seul calcul de limite, une seule fonction de métriques, les
mêmes images pour toutes les méthodes. B2 est décliné en Instance Norm, AdaBN, CORAL et
Flat-field, chacun avec et sans B3. Deux corrections par rapport à la première version de B2 :
AdaBN construit maintenant sa mémoire avec des statistiques BatchNorm estimées sur les images de
la mémoire (et non ImageNet), CORAL prend comme source tous les patchs normaux (et non le
coreset). La méthode finale est choisie sur la validation par une règle écrite à l'avance.

**3. Présenter rappel, FPR, AU-PRO et intervalles ; approfondir les échecs d'ombrage.** Fait :
le rappel n'est jamais affiché sans le FPR ; AU-PRO à FPR pixel 30 % ; intervalles bootstrap
appariés. Pour l'ombrage : tableau des défauts manqués par type de défaut et par intensité
(`REPORT.md` §5, `shading_missed_by_defect.csv`, `shading_missed_by_severity.csv`) et une variante Flat-field pensée pour les
gradients spatiaux, présentée comme exploratoire.

## Points tirés des retours aux autres groupes

| Point | Ce qui a été fait |
|---|---|
| Au moins 19 images de calibration pour α = 5 % | Calibration ≈ 43 à 64 images par catégorie ; `n_min` est calculé et affiché ; courbe QR4 pour n = 5 à 40 |
| Ne pas mélanger 224 et 256 px | Tout le protocole est en 256 px |
| CSV par image et manifestes | `scores.csv.gz`, `decisions_by_image.csv.gz`, `data/splits/seed_*/*.csv`, `manifest.json` |
| Exemple chiffré recalculable | `REPORT.md` §10 : limite, VP, FP, VN, FN, rappel, FPR, F1 recalculés à la main |
| Latence avec échauffement et répétitions | 5 passages d'échauffement, 30 mesures, p50 et p95, mémoire en Mo (`summary_costs.csv`) ; p50/p95 aussi dans `/metrics` |
| L'application doit vraiment exécuter les méthodes évaluées | En mode `MODEL_BACKEND=protocol`, l'API reconstruit les modèles de l'étude, applique l'alignement B2 et la lumière après redimensionnement comme l'expérience ; un test vérifie qu'elle renvoie **exactement** les scores et limites de l'expérience |
| Test d'intégration avec de vrais artefacts | `tests/protocol/test_end_to_end.py` : protocole complet sur un faux MVTec, puis l'app chargée sur ces artefacts |
| README racine avec statut, résultats et liens | Nouveau `README.md` ; l'ancien est dans `docs/BASELINE.md` |
| Reproductibilité Docker | `INSTALL_PROTOCOL=true MODEL_BACKEND=protocol docker compose up --build` pour le mode protocole ; CI : tests app, tests protocole, construction Docker |

## Limites qui restent

- Trois catégories d'objets, aucune texture.
- Éclairages synthétiques ; pas d'éclairage réel (MVTec AD 2 serait l'étape suivante).
- Les graines font varier à la fois le découpage et le coreset.
- Les intervalles bootstrap gardent les limites fixes : la variabilité due à la calibration est
  étudiée à part (QR4).
- Les 15 conditions réutilisent les mêmes images d'origine : elles ne sont pas indépendantes.
