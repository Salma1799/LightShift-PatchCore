# Ablations (générées automatiquement)

Graine 42, intensité d'éclairage 3, catégories : screw. Mesures sur la **validation** uniquement : ces réglages ne sont jamais choisis sur le test.

« origine » = éclairage d'origine ; « modifié » = moyenne sur les familles d'éclairage évaluées. « F1 source » = limite apprise sous l'éclairage d'origine ; « F1 B3 » = limite recalibrée sous l'éclairage évalué.

## Couches du réseau (Vanilla ; « B3 » = même modèle, limite recalibrée)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| layer2 | vanilla | origine | 0.896 | 0.960 | 0.919 | 0.333 | 0.919 | 0.333 | 0.944 | 19660 |
| layer2 | vanilla | modifié | 0.813 | 0.932 | 0.861 | 0.967 | 0.808 | 0.317 | 0.761 | 19660 |
| layer3 | vanilla | origine | 0.859 | 0.953 | 0.787 | 0.083 | 0.787 | 0.083 | 0.667 | 4915 |
| layer3 | vanilla | modifié | 0.738 | 0.901 | 0.859 | 0.983 | 0.655 | 0.167 | 0.533 | 4915 |
| layer2+layer3 | vanilla | origine | 0.914 | 0.970 | 0.889 | 0.333 | 0.889 | 0.333 | 0.889 | 19660 |
| layer2+layer3 | vanilla | modifié | 0.820 | 0.940 | 0.857 | 1.000 | 0.787 | 0.167 | 0.694 | 19660 |

## Taille du coreset, avec et sans B1 (même nombre de patchs gardés pour B1 et Vanilla)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 % | vanilla | origine | 0.935 | 0.982 | 0.912 | 0.083 | 0.912 | 0.083 | 0.861 | 1966 |
| 1 % | vanilla | modifié | 0.809 | 0.938 | 0.857 | 1.000 | 0.737 | 0.050 | 0.606 | 1966 |
| 1 % | b1 | origine | 0.861 | 0.956 | 0.794 | 0.167 | 0.794 | 0.167 | 0.694 | 1966 |
| 1 % | b1 | modifié | 0.776 | 0.922 | 0.861 | 0.817 | 0.710 | 0.200 | 0.589 | 1966 |
| 10 % | vanilla | origine | 0.914 | 0.970 | 0.889 | 0.333 | 0.889 | 0.333 | 0.889 | 19660 |
| 10 % | vanilla | modifié | 0.820 | 0.940 | 0.857 | 1.000 | 0.787 | 0.167 | 0.694 | 19660 |
| 10 % | b1 | origine | 0.917 | 0.969 | 0.866 | 0.167 | 0.866 | 0.167 | 0.806 | 19660 |
| 10 % | b1 | modifié | 0.878 | 0.958 | 0.891 | 0.617 | 0.774 | 0.133 | 0.661 | 19660 |
| 25 % | vanilla | origine | 0.898 | 0.963 | 0.904 | 0.333 | 0.904 | 0.333 | 0.917 | 49152 |
| 25 % | vanilla | modifié | 0.815 | 0.936 | 0.861 | 0.967 | 0.805 | 0.267 | 0.739 | 49152 |
| 25 % | b1 | origine | 0.889 | 0.957 | 0.886 | 0.250 | 0.886 | 0.250 | 0.861 | 49152 |
| 25 % | b1 | modifié | 0.871 | 0.954 | 0.888 | 0.717 | 0.796 | 0.150 | 0.694 | 49152 |

## Nombre n d'images cibles pour l'alignement B2 (limite B3 calculée sur toute la calibration)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| n = 1 | adabn | origine | 0.560 | 0.782 | 0.857 | 1.000 | 0.054 | 0.000 | 0.028 | 19660 |
| n = 1 | adabn | modifié | 0.562 | 0.796 | 0.857 | 1.000 | 0.167 | 0.067 | 0.100 | 19660 |
| n = 5 | adabn | origine | 0.824 | 0.941 | 0.865 | 0.500 | 0.630 | 0.083 | 0.472 | 19660 |
| n = 5 | adabn | modifié | 0.837 | 0.939 | 0.860 | 0.733 | 0.795 | 0.183 | 0.711 | 19660 |
| n = 10 | adabn | origine | 0.838 | 0.946 | 0.889 | 0.333 | 0.824 | 0.333 | 0.778 | 19660 |
| n = 10 | adabn | modifié | 0.826 | 0.936 | 0.868 | 0.717 | 0.758 | 0.100 | 0.639 | 19660 |
| n = 20 | adabn | origine | 0.796 | 0.921 | 0.831 | 0.750 | 0.836 | 0.250 | 0.778 | 19660 |
| n = 20 | adabn | modifié | 0.861 | 0.950 | 0.870 | 0.683 | 0.784 | 0.200 | 0.700 | 19660 |
| n = 64 (toutes) | adabn | origine | 0.861 | 0.954 | 0.901 | 0.250 | 0.886 | 0.250 | 0.861 | 19660 |
| n = 64 (toutes) | adabn | modifié | 0.851 | 0.947 | 0.858 | 0.633 | 0.813 | 0.183 | 0.733 | 19660 |
| n = 1 | coral | origine | 0.431 | 0.699 | 0.857 | 1.000 | 0.000 | 0.083 | 0.000 | 19660 |
| n = 1 | coral | modifié | 0.450 | 0.722 | 0.857 | 1.000 | 0.043 | 0.000 | 0.022 | 19660 |
| n = 5 | coral | origine | 0.458 | 0.694 | 0.867 | 0.917 | 0.000 | 0.167 | 0.000 | 19660 |
| n = 5 | coral | modifié | 0.585 | 0.795 | 0.859 | 0.983 | 0.188 | 0.133 | 0.111 | 19660 |
| n = 10 | coral | origine | 0.704 | 0.810 | 0.900 | 0.667 | 0.150 | 0.083 | 0.083 | 19660 |
| n = 10 | coral | modifié | 0.665 | 0.807 | 0.861 | 0.967 | 0.204 | 0.133 | 0.128 | 19660 |
| n = 20 | coral | origine | 0.873 | 0.947 | 0.897 | 0.583 | 0.604 | 0.083 | 0.444 | 19660 |
| n = 20 | coral | modifié | 0.810 | 0.925 | 0.868 | 0.850 | 0.695 | 0.183 | 0.572 | 19660 |
| n = 64 (toutes) | coral | origine | 0.847 | 0.945 | 0.919 | 0.333 | 0.806 | 0.333 | 0.750 | 19660 |
| n = 64 (toutes) | coral | modifié | 0.873 | 0.956 | 0.892 | 0.600 | 0.842 | 0.333 | 0.811 | 19660 |

## B1 avec une seule famille d'augmentation

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| brightness | b1 | origine | 0.919 | 0.973 | 0.866 | 0.167 | 0.866 | 0.167 | 0.806 | 19660 |
| brightness | b1 | modifié | 0.907 | 0.968 | 0.856 | 0.700 | 0.846 | 0.167 | 0.778 | 19660 |
| contrast | b1 | origine | 0.914 | 0.970 | 0.831 | 0.167 | 0.831 | 0.167 | 0.750 | 19660 |
| contrast | b1 | modifié | 0.865 | 0.954 | 0.835 | 0.783 | 0.805 | 0.167 | 0.717 | 19660 |
| gamma | b1 | origine | 0.891 | 0.960 | 0.800 | 0.250 | 0.800 | 0.250 | 0.722 | 19660 |
| gamma | b1 | modifié | 0.805 | 0.936 | 0.857 | 0.867 | 0.787 | 0.250 | 0.711 | 19660 |
| color_temperature | b1 | origine | 0.912 | 0.969 | 0.899 | 0.167 | 0.899 | 0.167 | 0.861 | 19660 |
| color_temperature | b1 | modifié | 0.807 | 0.937 | 0.863 | 0.933 | 0.759 | 0.167 | 0.650 | 19660 |
| shading | b1 | origine | 0.926 | 0.975 | 0.899 | 0.167 | 0.899 | 0.167 | 0.861 | 19660 |
| shading | b1 | modifié | 0.878 | 0.958 | 0.864 | 0.833 | 0.834 | 0.133 | 0.750 | 19660 |

## B1 sans la famille d'éclairage testée (éclairage jamais vu par B1)

| Réglage | Variante | Éclairage | AUROC | AP | F1 source | FPR source | F1 B3 | FPR B3 | Rappel B3 | Patchs en banque |
|---|---|---|---|---|---|---|---|---|---|---|
| sans brightness | b1 | origine | 0.880 | 0.955 | 0.853 | 0.250 | 0.853 | 0.250 | 0.806 | 19660 |
| sans brightness | b1 | modifié | 0.810 | 0.936 | 0.843 | 1.000 | 0.812 | 0.167 | 0.722 | 19660 |
| sans contrast | b1 | origine | 0.914 | 0.970 | 0.899 | 0.167 | 0.899 | 0.167 | 0.861 | 19660 |
| sans contrast | b1 | modifié | 0.856 | 0.953 | 0.857 | 1.000 | 0.780 | 0.000 | 0.639 | 19660 |
| sans gamma | b1 | origine | 0.900 | 0.966 | 0.862 | 0.083 | 0.862 | 0.083 | 0.778 | 19660 |
| sans gamma | b1 | modifié | 0.873 | 0.956 | 0.900 | 0.667 | 0.825 | 0.083 | 0.722 | 19660 |
| sans color_temperature | b1 | origine | 0.894 | 0.962 | 0.889 | 0.333 | 0.889 | 0.333 | 0.889 | 19660 |
| sans color_temperature | b1 | modifié | 0.938 | 0.979 | 0.857 | 1.000 | 0.914 | 0.167 | 0.889 | 19660 |
| sans shading | b1 | origine | 0.933 | 0.978 | 0.912 | 0.083 | 0.912 | 0.083 | 0.861 | 19660 |
| sans shading | b1 | modifié | 0.891 | 0.962 | 0.857 | 1.000 | 0.862 | 0.083 | 0.778 | 19660 |

## Lecture de « B1 sans la famille testée »

Pour chaque famille, la ligne « modifié » ne porte que sur cette famille, que B1 n'a pas vue. À comparer avec Vanilla (ablation coreset, 10 %) : si B1 n'aide que sur les familles qu'il a vues, son gain vient de la ressemblance entre les augmentations et le test, pas d'une vraie invariance.

