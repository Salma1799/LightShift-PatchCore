# Ablations (générées automatiquement)

Graine 42, intensité d'éclairage 3, catégories : carpet. Mesures sur la **validation** uniquement : ces réglages ne sont jamais choisis sur le test.

« origine » = éclairage d'origine ; « modifié » = moyenne sur les familles d'éclairage évaluées. « F1 source » = limite apprise sous l'éclairage d'origine ; « F1 B3 » = limite recalibrée sous l'éclairage évalué.

## Couches du réseau (Vanilla ; « B3 » = même modèle, limite recalibrée)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| layer2 | vanilla | origine | 0.926 | 0.980 | 0.881 | 0.750 | 0.881 | 0.750 | 0.963 | 17203 |
| layer2 | vanilla | modifié | 0.888 | 0.968 | 0.871 | 1.000 | 0.895 | 0.450 | 0.919 | 17203 |
| layer3 | vanilla | origine | 0.995 | 0.999 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 4300 |
| layer3 | vanilla | modifié | 0.968 | 0.991 | 0.871 | 1.000 | 0.931 | 0.475 | 0.993 | 4300 |
| layer2+layer3 | vanilla | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| layer2+layer3 | vanilla | modifié | 0.963 | 0.990 | 0.871 | 1.000 | 0.916 | 0.525 | 0.978 | 17203 |

## Taille du coreset, avec et sans B1 (même nombre de patchs gardés pour B1 et Vanilla)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 % | vanilla | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 1720 |
| 1 % | vanilla | modifié | 0.956 | 0.988 | 0.871 | 1.000 | 0.926 | 0.450 | 0.978 | 1720 |
| 1 % | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 1720 |
| 1 % | b1 | modifié | 0.954 | 0.987 | 0.902 | 0.700 | 0.912 | 0.650 | 1.000 | 1720 |
| 10 % | vanilla | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| 10 % | vanilla | modifié | 0.963 | 0.990 | 0.871 | 1.000 | 0.916 | 0.525 | 0.978 | 17203 |
| 10 % | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| 10 % | b1 | modifié | 0.958 | 0.989 | 0.897 | 0.750 | 0.917 | 0.550 | 0.985 | 17203 |
| 25 % | vanilla | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 43008 |
| 25 % | vanilla | modifié | 0.956 | 0.988 | 0.871 | 1.000 | 0.916 | 0.525 | 0.978 | 43008 |
| 25 % | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 43008 |
| 25 % | b1 | modifié | 0.965 | 0.990 | 0.900 | 0.725 | 0.925 | 0.550 | 1.000 | 43008 |

## Nombre n d'images cibles pour l'alignement B2 (limite B3 calculée sur toute la calibration)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| n = 1 | adabn | origine | 0.935 | 0.982 | 0.871 | 1.000 | 0.898 | 0.000 | 0.815 | 17203 |
| n = 1 | adabn | modifié | 0.899 | 0.970 | 0.871 | 1.000 | 0.860 | 0.150 | 0.800 | 17203 |
| n = 5 | adabn | origine | 0.917 | 0.977 | 0.871 | 1.000 | 0.871 | 1.000 | 1.000 | 17203 |
| n = 5 | adabn | modifié | 0.894 | 0.968 | 0.871 | 1.000 | 0.890 | 0.750 | 0.978 | 17203 |
| n = 10 | adabn | origine | 0.921 | 0.978 | 0.871 | 1.000 | 0.871 | 1.000 | 1.000 | 17203 |
| n = 10 | adabn | modifié | 0.882 | 0.965 | 0.880 | 0.925 | 0.896 | 0.725 | 0.985 | 17203 |
| n = 20 | adabn | origine | 0.917 | 0.977 | 0.871 | 1.000 | 0.871 | 1.000 | 1.000 | 17203 |
| n = 20 | adabn | modifié | 0.894 | 0.968 | 0.874 | 0.975 | 0.902 | 0.675 | 0.985 | 17203 |
| n = 56 (toutes) | adabn | origine | 0.921 | 0.978 | 0.871 | 1.000 | 0.871 | 1.000 | 1.000 | 17203 |
| n = 56 (toutes) | adabn | modifié | 0.896 | 0.969 | 0.874 | 0.975 | 0.894 | 0.775 | 0.993 | 17203 |
| n = 1 | coral | origine | 0.981 | 0.995 | 0.871 | 1.000 | 0.929 | 0.375 | 0.963 | 17203 |
| n = 1 | coral | modifié | 0.955 | 0.988 | 0.877 | 0.950 | 0.919 | 0.475 | 0.970 | 17203 |
| n = 5 | coral | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| n = 5 | coral | modifié | 0.956 | 0.988 | 0.902 | 0.675 | 0.907 | 0.600 | 0.978 | 17203 |
| n = 10 | coral | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| n = 10 | coral | modifié | 0.956 | 0.988 | 0.908 | 0.625 | 0.902 | 0.675 | 0.985 | 17203 |
| n = 20 | coral | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| n = 20 | coral | modifié | 0.957 | 0.988 | 0.908 | 0.600 | 0.905 | 0.650 | 0.985 | 17203 |
| n = 56 (toutes) | coral | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| n = 56 (toutes) | coral | modifié | 0.957 | 0.988 | 0.911 | 0.575 | 0.905 | 0.650 | 0.985 | 17203 |

## B1 avec une seule famille d'augmentation

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| brightness | b1 | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| brightness | b1 | modifié | 0.954 | 0.987 | 0.888 | 0.825 | 0.913 | 0.550 | 0.978 | 17203 |
| contrast | b1 | origine | 0.986 | 0.996 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| contrast | b1 | modifié | 0.961 | 0.989 | 0.882 | 0.875 | 0.913 | 0.550 | 0.978 | 17203 |
| gamma | b1 | origine | 0.986 | 0.996 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| gamma | b1 | modifié | 0.956 | 0.988 | 0.877 | 0.950 | 0.915 | 0.625 | 1.000 | 17203 |
| color_temperature | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| color_temperature | b1 | modifié | 0.965 | 0.990 | 0.880 | 0.925 | 0.920 | 0.525 | 0.985 | 17203 |
| shading | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| shading | b1 | modifié | 0.956 | 0.988 | 0.889 | 0.850 | 0.907 | 0.600 | 0.978 | 17203 |

## B1 sans la famille d'éclairage testée (éclairage jamais vu par B1)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| sans brightness | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| sans brightness | b1 | modifié | 0.968 | 0.991 | 0.900 | 0.750 | 0.931 | 0.500 | 1.000 | 17203 |
| sans contrast | b1 | origine | 0.972 | 0.993 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| sans contrast | b1 | modifié | 0.968 | 0.991 | 0.871 | 1.000 | 0.931 | 0.500 | 1.000 | 17203 |
| sans gamma | b1 | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| sans gamma | b1 | modifié | 0.921 | 0.979 | 0.871 | 1.000 | 0.893 | 0.500 | 0.926 | 17203 |
| sans color_temperature | b1 | origine | 0.981 | 0.995 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| sans color_temperature | b1 | modifié | 0.949 | 0.986 | 0.871 | 1.000 | 0.915 | 0.625 | 1.000 | 17203 |
| sans shading | b1 | origine | 0.977 | 0.994 | 0.915 | 0.625 | 0.915 | 0.625 | 1.000 | 17203 |
| sans shading | b1 | modifié | 0.958 | 0.990 | 0.885 | 0.875 | 0.912 | 0.500 | 0.963 | 17203 |

## Lecture de « B1 sans la famille testée »

Pour chaque famille, la ligne « modifié » ne porte que sur cette famille, que B1 n'a pas vue. À comparer avec Vanilla (ablation coreset, 10 %) : si B1 n'aide que sur les familles qu'il a vues, son gain vient de la ressemblance entre les augmentations et le test, pas d'une vraie invariance.

