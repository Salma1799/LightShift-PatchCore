# Ablations (générées automatiquement)

Graine 42, intensité d'éclairage 3, catégories : transistor. Mesures sur la **validation** uniquement : ces réglages ne sont jamais choisis sur le test.

« origine » = éclairage d'origine ; « modifié » = moyenne sur les familles d'éclairage évaluées. « F1 source » = limite apprise sous l'éclairage d'origine ; « F1 B3 » = limite recalibrée sous l'éclairage évalué.

## Couches du réseau (Vanilla ; « B3 » = même modèle, limite recalibrée)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| layer2 | vanilla | origine | 0.921 | 0.951 | 0.880 | 0.111 | 0.880 | 0.111 | 0.917 | 13107 |
| layer2 | vanilla | modifié | 0.876 | 0.890 | 0.648 | 0.667 | 0.780 | 0.067 | 0.767 | 13107 |
| layer3 | vanilla | origine | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 3276 |
| layer3 | vanilla | modifié | 0.984 | 0.989 | 0.685 | 0.689 | 0.914 | 0.078 | 0.933 | 3276 |
| layer2+layer3 | vanilla | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| layer2+layer3 | vanilla | modifié | 0.957 | 0.968 | 0.677 | 0.711 | 0.905 | 0.089 | 0.933 | 13107 |

## Taille du coreset, avec et sans B1 (même nombre de patchs gardés pour B1 et Vanilla)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 % | vanilla | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 1310 |
| 1 % | vanilla | modifié | 0.960 | 0.970 | 0.686 | 0.656 | 0.910 | 0.067 | 0.917 | 1310 |
| 1 % | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 1310 |
| 1 % | b1 | modifié | 0.986 | 0.983 | 0.858 | 0.211 | 0.898 | 0.133 | 0.967 | 1310 |
| 10 % | vanilla | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| 10 % | vanilla | modifié | 0.957 | 0.968 | 0.677 | 0.711 | 0.905 | 0.089 | 0.933 | 13107 |
| 10 % | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| 10 % | b1 | modifié | 0.989 | 0.986 | 0.838 | 0.256 | 0.912 | 0.089 | 0.950 | 13107 |
| 25 % | vanilla | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 32768 |
| 25 % | vanilla | modifié | 0.955 | 0.967 | 0.677 | 0.711 | 0.899 | 0.100 | 0.933 | 32768 |
| 25 % | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 32768 |
| 25 % | b1 | modifié | 0.987 | 0.985 | 0.839 | 0.233 | 0.919 | 0.078 | 0.950 | 32768 |

## Nombre n d'images cibles pour l'alignement B2 (limite B3 calculée sur toute la calibration)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| n = 1 | adabn | origine | 0.958 | 0.909 | 0.960 | 0.056 | 0.762 | 0.056 | 0.667 | 13107 |
| n = 1 | adabn | modifié | 0.852 | 0.800 | 0.765 | 0.400 | 0.509 | 0.100 | 0.483 | 13107 |
| n = 5 | adabn | origine | 0.963 | 0.925 | 0.917 | 0.056 | 0.870 | 0.056 | 0.833 | 13107 |
| n = 5 | adabn | modifié | 0.892 | 0.866 | 0.824 | 0.244 | 0.750 | 0.033 | 0.683 | 13107 |
| n = 10 | adabn | origine | 0.972 | 0.951 | 0.917 | 0.056 | 0.917 | 0.056 | 0.917 | 13107 |
| n = 10 | adabn | modifié | 0.912 | 0.879 | 0.858 | 0.144 | 0.779 | 0.044 | 0.750 | 13107 |
| n = 20 | adabn | origine | 0.958 | 0.909 | 0.917 | 0.056 | 0.917 | 0.056 | 0.917 | 13107 |
| n = 20 | adabn | modifié | 0.907 | 0.874 | 0.843 | 0.178 | 0.779 | 0.044 | 0.750 | 13107 |
| n = 43 (toutes) | adabn | origine | 0.977 | 0.961 | 0.917 | 0.056 | 0.870 | 0.056 | 0.833 | 13107 |
| n = 43 (toutes) | adabn | modifié | 0.913 | 0.880 | 0.854 | 0.156 | 0.771 | 0.056 | 0.750 | 13107 |
| n = 1 | coral | origine | 0.944 | 0.946 | 0.571 | 1.000 | 0.846 | 0.167 | 0.917 | 13107 |
| n = 1 | coral | modifié | 0.796 | 0.797 | 0.571 | 1.000 | 0.668 | 0.189 | 0.717 | 13107 |
| n = 5 | coral | origine | 0.995 | 0.994 | 0.889 | 0.167 | 0.960 | 0.056 | 1.000 | 13107 |
| n = 5 | coral | modifié | 0.993 | 0.991 | 0.830 | 0.278 | 0.942 | 0.033 | 0.933 | 13107 |
| n = 10 | coral | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| n = 10 | coral | modifié | 0.994 | 0.991 | 0.911 | 0.144 | 0.935 | 0.056 | 0.950 | 13107 |
| n = 20 | coral | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| n = 20 | coral | modifié | 0.991 | 0.988 | 0.897 | 0.156 | 0.920 | 0.078 | 0.950 | 13107 |
| n = 43 (toutes) | coral | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| n = 43 (toutes) | coral | modifié | 0.993 | 0.990 | 0.897 | 0.156 | 0.921 | 0.089 | 0.967 | 13107 |

## B1 avec une seule famille d'augmentation

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| brightness | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| brightness | b1 | modifié | 0.973 | 0.979 | 0.733 | 0.567 | 0.927 | 0.067 | 0.950 | 13107 |
| contrast | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| contrast | b1 | modifié | 0.969 | 0.975 | 0.763 | 0.456 | 0.935 | 0.056 | 0.950 | 13107 |
| gamma | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| gamma | b1 | modifié | 0.971 | 0.977 | 0.806 | 0.389 | 0.936 | 0.067 | 0.967 | 13107 |
| color_temperature | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| color_temperature | b1 | modifié | 0.966 | 0.975 | 0.732 | 0.544 | 0.933 | 0.044 | 0.933 | 13107 |
| shading | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| shading | b1 | modifié | 0.964 | 0.971 | 0.723 | 0.589 | 0.912 | 0.078 | 0.933 | 13107 |

## B1 sans la famille d'éclairage testée (éclairage jamais vu par B1)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| sans brightness | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| sans brightness | b1 | modifié | 0.972 | 0.972 | 0.917 | 0.056 | 0.917 | 0.056 | 0.917 | 13107 |
| sans contrast | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| sans contrast | b1 | modifié | 0.917 | 0.950 | 0.571 | 1.000 | 0.815 | 0.222 | 0.917 | 13107 |
| sans gamma | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| sans gamma | b1 | modifié | 0.995 | 0.994 | 0.585 | 0.944 | 0.957 | 0.000 | 0.917 | 13107 |
| sans color_temperature | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| sans color_temperature | b1 | modifié | 0.977 | 0.975 | 0.667 | 0.667 | 0.917 | 0.056 | 0.917 | 13107 |
| sans shading | b1 | origine | 0.995 | 0.994 | 0.960 | 0.056 | 0.960 | 0.056 | 1.000 | 13107 |
| sans shading | b1 | modifié | 0.995 | 0.994 | 0.917 | 0.056 | 0.923 | 0.111 | 1.000 | 13107 |

## Lecture de « B1 sans la famille testée »

Pour chaque famille, la ligne « modifié » ne porte que sur cette famille, que B1 n'a pas vue. À comparer avec Vanilla (ablation coreset, 10 %) : si B1 n'aide que sur les familles qu'il a vues, son gain vient de la ressemblance entre les augmentations et le test, pas d'une vraie invariance.

