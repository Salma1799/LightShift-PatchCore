# Ablations (générées automatiquement)

Graine 42, intensité d'éclairage 3, catégories : metal_nut. Mesures sur la **validation** uniquement : ces réglages ne sont jamais choisis sur le test.

« origine » = éclairage d'origine ; « modifié » = moyenne sur les familles d'éclairage évaluées. « F1 source » = limite apprise sous l'éclairage d'origine ; « F1 B3 » = limite recalibrée sous l'éclairage évalué.

## Couches du réseau (Vanilla ; « B3 » = même modèle, limite recalibrée)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| layer2 | vanilla | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| layer2 | vanilla | modifié | 0.915 | 0.974 | 0.921 | 0.714 | 0.876 | 0.114 | 0.848 | 13516 |
| layer3 | vanilla | origine | 0.995 | 0.999 | 0.945 | 0.000 | 0.945 | 0.000 | 0.897 | 3379 |
| layer3 | vanilla | modifié | 0.972 | 0.994 | 0.915 | 0.743 | 0.957 | 0.029 | 0.924 | 3379 |
| layer2+layer3 | vanilla | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| layer2+layer3 | vanilla | modifié | 0.989 | 0.998 | 0.913 | 0.800 | 0.963 | 0.057 | 0.945 | 13516 |

## Taille du coreset, avec et sans B1 (même nombre de patchs gardés pour B1 et Vanilla)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 % | vanilla | origine | 0.995 | 0.999 | 0.967 | 0.286 | 0.967 | 0.286 | 1.000 | 1351 |
| 1 % | vanilla | modifié | 0.985 | 0.997 | 0.904 | 0.886 | 0.971 | 0.029 | 0.952 | 1351 |
| 1 % | b1 | origine | 0.990 | 0.998 | 0.947 | 0.143 | 0.947 | 0.143 | 0.931 | 1351 |
| 1 % | b1 | modifié | 0.981 | 0.996 | 0.963 | 0.200 | 0.958 | 0.171 | 0.959 | 1351 |
| 10 % | vanilla | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| 10 % | vanilla | modifié | 0.989 | 0.998 | 0.913 | 0.800 | 0.963 | 0.057 | 0.945 | 13516 |
| 10 % | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| 10 % | b1 | modifié | 0.996 | 0.999 | 0.961 | 0.343 | 0.972 | 0.114 | 0.972 | 13516 |
| 25 % | vanilla | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 33792 |
| 25 % | vanilla | modifié | 0.987 | 0.997 | 0.922 | 0.714 | 0.975 | 0.029 | 0.959 | 33792 |
| 25 % | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 33792 |
| 25 % | b1 | modifié | 0.993 | 0.998 | 0.955 | 0.400 | 0.983 | 0.057 | 0.979 | 33792 |

## Nombre n d'images cibles pour l'alignement B2 (limite B3 calculée sur toute la calibration)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| n = 1 | adabn | origine | 0.916 | 0.981 | 0.900 | 0.571 | 0.885 | 0.000 | 0.793 | 13516 |
| n = 1 | adabn | modifié | 0.831 | 0.951 | 0.930 | 0.400 | 0.812 | 0.086 | 0.752 | 13516 |
| n = 5 | adabn | origine | 0.985 | 0.997 | 0.964 | 0.000 | 0.964 | 0.000 | 0.931 | 13516 |
| n = 5 | adabn | modifié | 0.936 | 0.985 | 0.931 | 0.229 | 0.907 | 0.057 | 0.848 | 13516 |
| n = 10 | adabn | origine | 0.990 | 0.998 | 0.964 | 0.000 | 0.964 | 0.000 | 0.931 | 13516 |
| n = 10 | adabn | modifié | 0.894 | 0.969 | 0.928 | 0.257 | 0.836 | 0.057 | 0.779 | 13516 |
| n = 20 | adabn | origine | 0.985 | 0.997 | 0.964 | 0.000 | 0.982 | 0.000 | 0.966 | 13516 |
| n = 20 | adabn | modifié | 0.929 | 0.983 | 0.927 | 0.229 | 0.894 | 0.057 | 0.834 | 13516 |
| n = 44 (toutes) | adabn | origine | 0.990 | 0.998 | 0.964 | 0.000 | 0.964 | 0.000 | 0.931 | 13516 |
| n = 44 (toutes) | adabn | modifié | 0.921 | 0.980 | 0.931 | 0.229 | 0.894 | 0.057 | 0.834 | 13516 |
| n = 1 | coral | origine | 0.345 | 0.732 | 0.892 | 1.000 | 0.065 | 0.143 | 0.034 | 13516 |
| n = 1 | coral | modifié | 0.432 | 0.755 | 0.892 | 1.000 | 0.024 | 0.114 | 0.014 | 13516 |
| n = 5 | coral | origine | 0.956 | 0.989 | 0.935 | 0.571 | 0.912 | 0.286 | 0.897 | 13516 |
| n = 5 | coral | modifié | 0.946 | 0.985 | 0.921 | 0.714 | 0.924 | 0.143 | 0.890 | 13516 |
| n = 10 | coral | origine | 1.000 | 1.000 | 0.951 | 0.429 | 0.964 | 0.000 | 0.931 | 13516 |
| n = 10 | coral | modifié | 0.977 | 0.995 | 0.921 | 0.714 | 0.945 | 0.057 | 0.910 | 13516 |
| n = 20 | coral | origine | 1.000 | 1.000 | 0.983 | 0.143 | 0.983 | 0.143 | 1.000 | 13516 |
| n = 20 | coral | modifié | 0.987 | 0.997 | 0.958 | 0.371 | 0.965 | 0.114 | 0.959 | 13516 |
| n = 44 (toutes) | coral | origine | 1.000 | 1.000 | 0.983 | 0.143 | 0.983 | 0.143 | 1.000 | 13516 |
| n = 44 (toutes) | coral | modifié | 0.987 | 0.997 | 0.955 | 0.400 | 0.965 | 0.143 | 0.966 | 13516 |

## B1 avec une seule famille d'augmentation

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| brightness | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| brightness | b1 | modifié | 0.990 | 0.998 | 0.952 | 0.371 | 0.962 | 0.171 | 0.966 | 13516 |
| contrast | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| contrast | b1 | modifié | 0.989 | 0.998 | 0.927 | 0.600 | 0.971 | 0.057 | 0.959 | 13516 |
| gamma | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| gamma | b1 | modifié | 0.994 | 0.999 | 0.948 | 0.457 | 0.969 | 0.143 | 0.972 | 13516 |
| color_temperature | b1 | origine | 1.000 | 1.000 | 0.983 | 0.143 | 0.983 | 0.143 | 1.000 | 13516 |
| color_temperature | b1 | modifié | 0.981 | 0.996 | 0.930 | 0.629 | 0.961 | 0.143 | 0.959 | 13516 |
| shading | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| shading | b1 | modifié | 0.991 | 0.998 | 0.940 | 0.543 | 0.972 | 0.086 | 0.966 | 13516 |

## B1 sans la famille d'éclairage testée (éclairage jamais vu par B1)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| sans brightness | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| sans brightness | b1 | modifié | 0.990 | 0.998 | 0.951 | 0.429 | 0.949 | 0.286 | 0.966 | 13516 |
| sans contrast | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| sans contrast | b1 | modifié | 1.000 | 1.000 | 0.935 | 0.571 | 0.967 | 0.286 | 1.000 | 13516 |
| sans gamma | b1 | origine | 1.000 | 1.000 | 0.967 | 0.286 | 0.967 | 0.286 | 1.000 | 13516 |
| sans gamma | b1 | modifié | 0.956 | 0.990 | 0.906 | 0.857 | 0.929 | 0.143 | 0.897 | 13516 |
| sans color_temperature | b1 | origine | 1.000 | 1.000 | 0.983 | 0.143 | 0.983 | 0.143 | 1.000 | 13516 |
| sans color_temperature | b1 | modifié | 0.985 | 0.997 | 0.892 | 1.000 | 0.964 | 0.000 | 0.931 | 13516 |
| sans shading | b1 | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |
| sans shading | b1 | modifié | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 13516 |

## Lecture de « B1 sans la famille testée »

Pour chaque famille, la ligne « modifié » ne porte que sur cette famille, que B1 n'a pas vue. À comparer avec Vanilla (ablation coreset, 10 %) : si B1 n'aide que sur les familles qu'il a vues, son gain vient de la ressemblance entre les augmentations et le test, pas d'une vraie invariance.

