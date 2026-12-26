# Reproduire les résultats

Trois façons, de la plus simple à la plus complète. Toutes utilisent le même code et la même
configuration (`configs/protocol.yaml`) ; les partitions sont vérifiées par empreinte SHA-256.

## 1. Google Colab (GPU gratuit, sans vérification de téléphone)

1. Ouvrir https://colab.research.google.com → *Fichier → Importer un notebook* → `notebooks/protocole_colab.ipynb`.
2. *Exécution → Modifier le type d'exécution* → **GPU T4**.
3. Laisser `MODE = "rapide"` pour un premier essai, puis `MODE = "complet"`.
4. *Exécution → Tout exécuter*. Accepter l'accès à Google Drive : chaque graine y est copiée dès qu'elle est
   finie ; si la session se coupe, relancer *Tout exécuter* reprend les graines déjà faites.
5. Le notebook télécharge MVTec AD (dataset Kaggle `ipythonx/mvtec-ad`). Si une clé est demandée :
   kaggle.com → *Settings* → *API* → *Create New Token*, puis choisir `kaggle.json`.
6. Vérifier la cellule de comptage : metal_nut 220 | 115, screw 320 | 160, transistor 213 | 100, carpet 280 | 117.
7. Récupérer `resultats_<mode>.zip` (téléchargé, et copié dans `LightShift_resultats` sur Drive).

## 2. Kaggle (GPU, compte avec téléphone vérifié)

`notebooks/protocole_kaggle.ipynb` : ajouter le dataset `ipythonx/mvtec-ad` (*Add Input*), *Settings →
Accelerator → GPU T4 x2*, *Internet → On*, puis *Run All*.

## 3. En local

```bash
pip install -r requirements-app.txt -r requirements-protocol.txt
# MVTec AD décompressé dans data/raw/mvtec_anomaly_detection (ou --data-root <dossier>)
python -m src.protocol.splits --verify          # partitions + contrôle des empreintes
python -m src.protocol.run_protocol --artifacts # scores par image (toutes graines, toutes intensités)
python -m src.protocol.analyze_protocol         # REPORT.md, tableaux, figures
python -m src.protocol.ablations                # ABLATIONS.md (validation, graine 42, intensité 3)
python -m pytest -q                             # tests (dont le passage complet sur un faux MVTec)
```

Options utiles : `--quick` (graine 42, intensité 3), `--seeds 123`, `--categories screw`, `--device cpu`.

## Ce qu'on doit retrouver

- `results/protocol/run_info.json` : commit, versions de torch et timm, GPU, empreintes des partitions,
  pics mémoire. Deux exécutions sur le même commit et les mêmes partitions donnent les mêmes scores
  (à l'arrondi GPU près).
- `results/protocol/scores.csv.gz` : un score par image ; tous les chiffres du rapport se recalculent
  depuis ce fichier (`python -m src.protocol.analyze_protocol`), sans GPU.
- L'application en mode `MODEL_BACKEND=protocol` redonne exactement ces scores (test
  `tests/protocol/test_end_to_end.py`).

## Faire reproduire par une autre équipe

Le sujet demande une reproduction par une équipe paire. Lui donner : ce fichier, le lien du dépôt, le
commit de `run_info.json` et `data/splits/` (manifeste + empreintes). Elle compare son `REPORT.md` au nôtre.
