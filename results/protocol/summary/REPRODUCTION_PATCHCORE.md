# GO/NO-GO 1 : reproduction de PatchCore Vanilla (généré automatiquement)

AUROC image de Vanilla, condition d'origine (sans changement d'éclairage), sur validation + test réunis, c'est-à-dire exactement le jeu de test officiel de MVTec AD. Moyenne sur les graines 42, 123, 456 (entre crochets : la plus basse et la plus haute). Référence : PatchCore-10 % (même taille de coreset), Roth et al., CVPR 2022, tableau S1.

| Catégorie | Images | Nous | Publié | Écart (points) | ± 1 point |
|---|---|---|---|---|---|
| carpet | 117 | 0.988 [0.986 ; 0.990] | 0.987 | +0.1 | oui |
| metal_nut | 115 | 0.997 [0.995 ; 0.999] | 1.000 | -0.3 | oui |
| screw | 160 | 0.931 [0.911 ; 0.949] | 0.970 | -3.9 | non |
| transistor | 100 | 0.998 [0.998 ; 0.999] | 1.000 | -0.2 | oui |

**GO : 3 catégorie(s) sur 4 à ± 1 point des valeurs publiées (le sujet en demande 3).**

Ce qui diffère de l'article : la banque n'utilise que 60 % des images normales d'entraînement (le reste sert à la calibration B3 et à l'adaptation B2), et les images sont en 256 × 256 sans recadrage à 224. Les catégories hors tolérance sont gardées telles quelles dans le tableau.

Indice pour screw : la baseline d'origine (anomalib, banque construite sur toutes les images d'entraînement, `results/baseline_metrics.csv`) donnait 0,969, presque la valeur publiée. L'écart vient donc surtout de la banque plus petite, sur une catégorie où les vis sont orientées de façon très variable.
