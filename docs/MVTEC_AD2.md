# Validation externe sur MVTec AD 2 (vrais changements d'éclairage)

**Écrit le 27 décembre 2026, avant tout calcul sur MVTec AD 2.** Ce fichier n'est pas modifié après le
calcul ; les résultats sont dans `results/mvtec_ad2/RESULTATS_MVTEC_AD2.md`.

Le sujet prévoit une validation externe sur MVTec AD 2 (semaine 11). Nos résultats principaux portent sur
des éclairages **synthétiques** appliqués à MVTec AD. MVTec AD 2 contient des photos prises sous de
**vrais** éclairages différents (sur-exposé, sous-exposé, autres réglages de lumière), jamais utilisées
pour régler quoi que ce soit.

## Ce qui est fixé avant le calcul

| Élément | Choix | Raison |
|---|---|---|
| Catégories | `sheet_metal`, `fruit_jelly` | Parmi les plus légères (1,5 et 1,2 Go) ; une pièce métallique proche de `metal_nut` et un objet translucide |
| Graine | 42 | Celle des artefacts de l'application |
| Modèle | `configs/protocol.yaml` sans aucun changement : WRN50-2, layer2 + layer3, coreset 10 %, 256 × 256 | Aucun réglage pour AD 2 |
| Pré-traitement | Image entière ramenée à 256 × 256 (pas de recadrage) | Comme pour MVTec AD ; les images AD 2 ne sont pas carrées, la déformation touche toutes les méthodes de la même façon |
| Banque | Toutes les images de `train/good` (éclairage régulier) | |
| Calibration | `validation/good` (éclairage régulier), limite conforme α = 0,10 | 19 et 37 images, au-dessus du minimum de 9 |
| Méthodes | Vanilla, **B2-Instance Norm** (méthode retenue), B1 (budget égal) | Elles n'ont besoin d'aucune image du nouvel éclairage. CORAL et AdaBN sont exclus : AD 2 ne fournit pas d'images saines de chaque éclairage hors du test |
| Test | `test_public`, seule partie étiquetée ; l'éclairage est lu dans le nom du fichier | `test_private` n'est noté que par le serveur de MVTec |
| Décision 1 | **Limite d'origine** : celle de `validation/good` | Ce que ferait l'usine sans recalibrer |
| Décision 2 (exploratoire) | **B3, autres éclairages** : pour un éclairage modifié L, limite conforme sur les pièces saines de `test_public` prises sous les *autres* éclairages modifiés, appliquée sous L seulement | Il n'y a que 4 ou 5 pièces saines par éclairage : B3 sous L lui-même demanderait au moins 9 images |
| Statistiques | Rappel, FPR et F1 regroupés sur les éclairages modifiés, intervalles bootstrap à 95 % (2 000 tirages, normales et défauts à part, par bloc catégorie × éclairage) ; différences appariées face à Vanilla ; AUROC et AU-PRO par catégorie | Mêmes outils que le protocole principal |

## Hypothèses (écrites avant le calcul)

| Id | Hypothèse | Comment on la juge |
|---|---|---|
| A1 | Sous éclairage réel, la limite d'origine de Vanilla donne trop de fausses alertes | FPR regroupé sur les éclairages modifiés > 0,10, borne basse de l'intervalle comprise |
| A2 | B2-Instance Norm réduit les fausses alertes face à Vanilla, avec la même limite d'origine | ΔFPR < 0 et intervalle entièrement sous 0 |
| A3 | B1 n'apporte pas de gain net : ses augmentations synthétiques ne couvrent pas les vrais éclairages | Intervalle de ΔF1 face à Vanilla contenant 0 |
| A4 | B3 sur les autres éclairages réduit le FPR de Vanilla face à la limite d'origine, sans tenir α sous chaque éclairage (les éclairages ne sont pas échangeables entre eux) | FPR regroupé plus bas qu'avec la limite d'origine ; au moins un éclairage au-dessus de 0,10 |

## Ce qu'il faut savoir pour lire les résultats

- Avant de figer ce protocole, nous avons lu les dépôts publics d'autres équipes (EQ01, EQ11, EQ12) qui ont
  testé MVTec AD 2 avec d'autres réglages. Aucun de nos choix n'en dépend : les paramètres du modèle sont
  ceux de `configs/protocol.yaml`, figés bien avant.
- Peu d'images par éclairage (4 ou 5 pièces saines, 15 défauts) : les chiffres par éclairage sont
  indicatifs ; seuls les totaux regroupés ont des intervalles.
- Les pièces saines d'un même numéro sous des éclairages différents peuvent être le même objet photographié
  plusieurs fois : la décision 2 calibre sur d'autres photos, mais pas forcément sur d'autres objets.

## Reproduire

Sur Kaggle (GPU T4, Internet activé) : `notebooks/mvtec_ad2_kaggle.ipynb` télécharge les deux catégories
depuis le site de MVTec et lance tout. En local, après avoir décompressé les archives :

```bash
python -m src.protocol.mvtec_ad2 --data-root <dossier MVTec AD 2> --categories sheet_metal fruit_jelly
```

Données : MVTec AD 2, licence CC BY-NC-SA 4.0, https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2
(Heckler-Kram et al., 2025). Les images ne sont pas dans le dépôt.
