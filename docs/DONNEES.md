# Données

## MVTec AD (étude principale)

- **Source** : MVTec Anomaly Detection (Bergmann et al., CVPR 2019), https://www.mvtec.com/company/research/datasets/mvtec-ad.
  Sur Kaggle, la copie `ipythonx/mvtec-ad` a été utilisée (mêmes fichiers).
- **Licence** : CC BY-NC-SA 4.0 (usage non commercial). Les images ne sont pas dans le dépôt : seules les listes
  de fichiers (partitions) et les résultats le sont.
- **Emplacement attendu** : `data/raw/mvtec_anomaly_detection/<catégorie>/{train/good, test/<type>, ground_truth/<type>}`.
- **Catégories** : 3 objets et 1 texture, choisis pour avoir des pièces sensibles à la lumière (métal, petites
  pièces orientées, composant électronique) et une texture (remarque de l'évaluation).

| Catégorie | Type | train/good (officiel) | test officiel (sains + défauts) | Types de défauts |
|---|---|---|---|---|
| metal_nut | objet | 220 | 115 (22 + 93) | bent, color, flip, scratch |
| screw | objet | 320 | 160 (41 + 119) | manipulated_front, scratch_head, scratch_neck, thread_side, thread_top |
| transistor | objet | 213 | 100 (60 + 40) | bent_lead, cut_lead, damaged_case, misplaced |
| carpet | texture | 280 | 117 (28 + 89) | color, cut, hole, metal_contamination, thread |

## Partitions (figées avant toute transformation d'éclairage)

Construites par `python -m src.protocol.splits`, une fois par graine, **par image d'origine** et **avant** toute
augmentation : une même photo ne peut jamais se retrouver dans deux rôles. Le test officiel est coupé en validation
et test en gardant la proportion de chaque type de défaut. Chaque partition a une empreinte SHA-256
(`data/splits/manifest.json`) que les calculs vérifient (`python -m src.protocol.splits --verify`).

| Rôle | Part | Sert à |
|---|---|---|
| Banque (`bank`) | 60 % de train/good | mémoire de PatchCore (et de B1) |
| Adaptation (`adapt`) | 20 % de train/good | alignement B2 (AdaBN, CORAL) sous le nouvel éclairage |
| Calibration (`calibration`) | 20 % de train/good | limite conforme : d'origine pour Vanilla, sous l'éclairage cible pour B3 |
| Validation | 30 % du test officiel | choix de la méthode et des réglages |
| Test | 70 % du test officiel | résultats finaux, jamais utilisé pour un choix |

Effectifs (identiques pour les graines 42, 123 et 456 ; seules les images tirées changent) :

| Catégorie | Banque | Adaptation | Calibration | Validation (sains / défauts) | Test (sains / défauts) |
|---|---|---|---|---|---|
| metal_nut | 132 | 44 | 44 | 7 / 29 | 15 / 64 |
| screw | 192 | 64 | 64 | 12 / 36 | 29 / 83 |
| transistor | 128 | 43 | 42 | 18 / 12 | 42 / 28 |
| carpet | 168 | 56 | 56 | 8 / 27 | 20 / 62 |

Validation + test = exactement le test officiel de MVTec AD (même nombre d'images), ce qui permet la comparaison
aux valeurs publiées (GO/NO-GO 1).

## Éclairages modifiés (synthétiques)

Appliqués après redimensionnement à 256 × 256, par `src/augmentation/lighting_shifts.py` (même code pour les
expériences et l'application). 5 familles × 3 intensités = 15 conditions, plus l'éclairage d'origine.

| Famille | Intensité 1 | Intensité 2 | Intensité 3 |
|---|---|---|---|
| Luminosité (`brightness`) : image × facteur | × 0,8 | × 0,6 | × 0,4 |
| Contraste (`contrast`) : écart à 0,5 × facteur | × 0,8 | × 0,6 | × 0,4 |
| Gamma (`gamma`) : image ^ γ | γ = 0,7 (plus clair) | γ = 1,5 | γ = 2,0 |
| Lumière jaune (`color_temperature`) : rouge, vert, bleu | 1,10 ; 1,0 ; 0,90 | 1,20 ; 1,0 ; 0,80 | 1,30 ; 1,0 ; 0,70 |
| Ombre sur le côté (`shading`) : dégradé horizontal | de 0,8 à 1 | de 0,6 à 1 | de 0,4 à 1 |

L'intensité 1 du gamma éclaircit l'image, les intensités 2 et 3 l'assombrissent : la « force » ne va donc pas
dans le même sens pour toutes les intensités de cette famille.

## MVTec AD 2 (validation externe, vrais éclairages)

- **Source** : MVTec AD 2 (Heckler-Kram et al., 2025), https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2,
  licence CC BY-NC-SA 4.0. Téléchargé par catégorie directement sur Kaggle par `notebooks/mvtec_ad2_kaggle.ipynb`.
- **Catégories** : sheet_metal et fruit_jelly (parmi les plus légères).
- **Rôles** : banque = train/good, calibration = validation/good (éclairage régulier) ; test = `test_public`, seule
  partie étiquetée, où l'éclairage est dans le nom du fichier (`regular`, `overexposed`, `underexposed`, `shift_1`…).
  `test_private` et `test_private_mixed` ne sont pas utilisés (notés seulement par le serveur de MVTec).
- **Effectifs attendus** : sheet_metal 137 / 19 / 114 images (6 éclairages × 4 sains + 15 défauts) ;
  fruit_jelly 263 / 37 / 80 (4 éclairages × 5 sains + 15 défauts). Les effectifs réels sont écrits dans
  `results/mvtec_ad2/run_info.json` par le calcul.
- Protocole complet, figé avant le calcul : `docs/MVTEC_AD2.md`.
