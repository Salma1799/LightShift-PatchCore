# Contrat d'API — LightShift-PatchCore (livrable D11)

> À valider par les trois membres. Toute modification doit être notée ici.

Documentation interactive : `http://localhost:8000/docs` (générée automatiquement par FastAPI).

## Vue d'ensemble

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/` | GET | Interface web (banc d'inspection) |
| `/health` | GET | L'API et le modèle sont-ils prêts ? |
| `/predict` | POST | Analyser une image → score, décision, carte d'anomalie |
| `/calibrate` | POST | Brique B3 : recalculer le seuil avec des images normales d'un nouvel éclairage |
| `/calibrate/{category}` | DELETE | Revenir au seuil par défaut |
| `/drift` | POST | Vue de dérive : score d'une image sous les 16 conditions de lumière, pour les trois méthodes, chacune avec SA limite |
| `/study` | GET | Résultats du protocole commun (`results/protocol/summary/study_summary.json`), 404 tant qu'ils n'existent pas |
| `/study/file/{name}` | GET | Un fichier de résultats d'une liste fixe (`app/core/study_files.py` : résumés par catégorie et par éclairage, ablations, QR4, localisation, coûts, reproduction, figures, MVTec AD 2, vérification de l'application), en CSV ou PNG. 404 hors liste ou fichier absent. Sert à l'onglet « Résultats de l'étude » |
| `/examples/{category}` | GET | Pièce d'exemple pour la démo : vraie photo MVTec (si le vrai modèle et le dataset sont là) ou pièce dessinée. `kind=good|bad|calibration`, `seed`, `defect` (optionnel). En-têtes `X-Example-Source`, `X-Example-Name`, `X-Example-Defect` |
| `/preview` | POST | Vignettes de la pièce envoyée sous chaque éclairage (`normal` + les 5 changements), à la sévérité demandée ; même transformation que les expériences (256 × 256 puis éclairage), sans modèle. Sert aux boutons « Lumière de l'atelier » |
| `/examples/{category}/contour` | GET | Contour du vrai défaut d'une photo MVTec défectueuse (`name` = valeur de `X-Example-Name`), en PNG transparent de la taille de la photo, tracé à partir du masque `ground_truth` de MVTec. 404 pour une pièce saine ou sans masque. L'interface le superpose à la photo et aux trois cartes de résultat (case « Vrai défaut ») |
| `/metrics` | GET | Compteurs (analyses, décisions, latence moyenne, **p50 et p95**, seuils actuels) |
| `/history` | GET | Historique des inspections : `inspections` (dernières pièces, les méthodes d'une même pièce regroupées par `inspection_id`, avec décision, score, limite, origine de la limite et heure de recalibration) et `summary` (par méthode : analyses, rejets, fausses alertes et défauts manqués quand la vérité est connue). `limit` = 30 par défaut |
| `/history/export.csv` | GET | Tout l'historique en CSV (une ligne par analyse) |
| `/history` | DELETE | Vide l'historique |

Valeurs autorisées :
- `category` : `metal_nut`, `screw`, `transistor`
- `method` :
  - `baseline` : PatchCore d'origine (Vanilla), limite apprise sous la lumière d'origine ;
  - `b3` : **même modèle**, limite recalculée automatiquement pour l'éclairage de la requête
    (calibration conforme sur des images normales de calibration, jamais sur le test) ;
  - `lightshift` : méthode retenue **sur la validation** par le protocole commun (par ex. B2-CORAL+B3),
    disponible avec `MODEL_BACKEND=protocol`.
- `shift` : `brightness`, `contrast`, `gamma`, `color_temperature`, `shading` — `severity` : 1, 2, 3

## POST /predict

Requête `multipart/form-data` :

| Champ | Obligatoire | Description |
|---|---|---|
| `image` | oui | Fichier PNG ou JPG (max 10 Mo) |
| `category` | oui | Catégorie de la pièce |
| `method` | non (`baseline`) | Méthode de détection |
| `shift`, `severity` | non | **Démo uniquement** : applique un changement d'éclairage avant l'analyse (mêmes transformations que `src/augmentation/lighting_shifts.py`) |

Réponse 200 :

```json
{
  "category": "screw",
  "method": "baseline",
  "score": 0.734,
  "threshold": 0.5,
  "threshold_source": "default",
  "decision": "anomaly",
  "anomaly_map": "<PNG base64 : carte de chaleur superposée à l'image>",
  "processed_image": null,
  "applied_shift": null,
  "applied_severity": null,
  "inference_time_ms": 412.3,
  "model_backend": "patchcore",
  "model_version": "patchcore-wrn50-l2l3-cs0.1-k9"
}
```

Règle de décision : `decision = "anomaly"` si `score > threshold` (inégalité stricte).
`threshold_source` : `calibrated` si l'utilisateur a recalculé la limite via `/calibrate`,
`auto` si la limite a été recalculée automatiquement pour l'éclairage (méthodes `b3` et `lightshift`),
`default` sinon (limite de la lumière d'origine). Priorité : `calibrated` > `auto` > `default`.

## POST /calibrate (brique B3)

| Champ | Obligatoire | Description |
|---|---|---|
| `images` | oui (plusieurs) | Images **normales** prises sous le nouvel éclairage |
| `category` | oui | Catégorie |
| `alpha` | non (0.1) | Taux de fausses alertes visé (0 < alpha < 1) |
| `method` | non (`baseline`) | Méthode dont on recalibre le seuil |
| `shift`, `severity` | non | **Démo uniquement** : applique ce changement d'éclairage aux images avant le calcul |

Calcul (identique à B3) : scores triés s(1) ≤ … ≤ s(n), `k = ceil((n+1)(1-alpha))`, seuil = s(k).
Si `n` est trop petit (`k > n`), l'API refuse avec une erreur 422 qui indique le nombre minimum
(9 images pour alpha = 0.1, 19 pour alpha = 0.05).

Réponse 200 :

```json
{
  "category": "screw", "method": "baseline", "n_images": 20, "alpha": 0.1,
  "new_threshold": 0.62, "previous_threshold": 0.5,
  "scores_min": 0.41, "scores_max": 0.71,
  "calibrated_at": "2026-11-22T11:00:00+00:00",
  "note": "Garantie : FPR <= alpha en moyenne si ..."
}
```

Les seuils recalibrés sont enregistrés dans `app_state/thresholds.json` et survivent à un redémarrage.

⚠️ Les images envoyées à `/calibrate` ne doivent pas être réutilisées pour évaluer le modèle.

## POST /drift (vue de dérive des scores)

Requête `multipart/form-data` : `image` (PNG/JPG) et `category`.

L'image est analysée sous la lumière normale puis sous les 15 conditions de l'expérience
(5 lumières × 3 intensités), par les trois méthodes. Chaque point porte la limite utilisée **pour cet éclairage** et le
rapport `ratio = score / limite` (au-dessus de 1 : alerte), ce qui permet de comparer des
méthodes dont les scores n'ont pas la même échelle. Réponse :

```json
{
  "category": "screw",
  "series": [
    {
      "method": "baseline", "threshold": 0.5, "threshold_source": "default", "error": null,
      "points": [
        {"shift": null, "severity": null, "score": 0.41, "threshold": 0.5, "ratio": 0.82, "alert": false},
        {"shift": "brightness", "severity": 1, "score": 0.63, "threshold": 0.5, "ratio": 1.26, "alert": true}
      ]
    },
    {"method": "b3", "...": "..."},
    {"method": "lightshift", "...": "..."}
  ]
}
```

Si une méthode n'est pas disponible avec le modèle chargé (LightShift hors `MODEL_BACKEND=protocol`),
`points` est vide et `error` explique pourquoi.

## GET /study

Renvoie le résumé du protocole commun produit par `python -m src.protocol.analyze_protocol` :
α, taille minimale de calibration, graines, catégories, conditions, méthode retenue sur la
validation et règle de sélection, rappel / FPR / F1 / AUROC sur le test avec intervalles à 95 %,
écart apparié de la méthode retenue avec B3 et avec Vanilla, résultats par type d'éclairage,
métriques pixel (AU-PRO), coûts (latence p50/p95, mémoire), et la provenance (commit, appareil).
Les nombres affichés par l'interface viennent uniquement de ce fichier.

## Scores du vrai PatchCore

Par défaut (`SCORE_MODE=raw`), l'API renvoie les **scores bruts** de PatchCore, avant le
post-processor d'anomalib, et la limite par défaut est la limite brute apprise par anomalib
(`post_processor.image_threshold`). Le post-processor normalise et **coupe** les scores dans [0, 1] :
sous un fort changement de lumière, toutes les images vaudraient 1,0 et la recalibration (B3) ne
pourrait plus rien distinguer. `SCORE_MODE=normalized` rétablit les scores normalisés (limite 0,5).

## Historique (`/predict` le remplit)

`/predict` accepte deux champs facultatifs : `inspection_id` (regroupe les analyses d'une même pièce par plusieurs
méthodes) et `truth` (`normal` ou `anomaly`, quand la vérité est connue, comme pour les pièces d'exemple). Chaque
analyse ajoute une ligne à `app_state/history.csv`, relu au redémarrage.

## GET /metrics

```json
{
  "predict_requests": 42, "predict_errors": 0,
  "decisions": {"normal": 30, "anomaly": 12}, "calibrations": 2,
  "mean_inference_ms": 31.4,
  "latency_ms": {"p50": 28.0, "p95": 55.2, "window": 42},
  "thresholds": {"baseline:screw": {"threshold": 0.62, "source": "calibrated"}}
}
```

Les percentiles portent sur les 500 dernières analyses (`window`). Ils répondent à la question
QR5 du sujet (coût en latence).

## Codes d'erreur

| Code | Cas |
|---|---|
| 400 | Fichier vide, illisible, pas une image, trop lourd, trop d'images |
| 422 | Paramètre invalide (catégorie, méthode, shift, sévérité, alpha) ou pas assez d'images de calibration |
| 501 | Méthode indisponible avec le modèle chargé (`lightshift` hors `MODEL_BACKEND=protocol`) |
| 503 | Modèle indisponible (checkpoints absents) |

Toutes les erreurs renvoient `{"detail": "message lisible"}`.

## Modèles derrière l'API (`MODEL_BACKEND`)

| Valeur | Modèle | Méthodes |
|---|---|---|
| `mock` (défaut) | Mini-PatchCore de démonstration sur des pièces dessinées | `baseline`, `b3`, `lightshift` (illustratif) |
| `patchcore` | Checkpoints anomalib de la baseline (`results/models/`) | `baseline`, `b3` |
| `protocol` | Modèles du protocole commun reconstruits depuis `results/protocol/artifacts/` | `baseline`, `b3`, `lightshift` |

Avec `protocol`, l'API applique l'éclairage **après** le redimensionnement, exactement comme
l'expérience, et vérifie l'empreinte des poids du backbone : un score renvoyé par l'API est
identique au score enregistré dans `scores.csv.gz` pour la même image (test d'intégration
`tests/protocol/test_end_to_end.py`). Variables : `PROTOCOL_DIR` (défaut `results/protocol`),
`PROTOCOL_SEED` (42), `PROTOCOL_SPLITS` (`data/splits`), `MVTEC_ROOT` (nécessaire pour CORAL,
qui se réadapte sur les images d'adaptation).
