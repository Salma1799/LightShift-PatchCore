# Ablations : résumé sur toutes les catégories (généré automatiquement)

Catégories : carpet, metal_nut, screw, transistor. Validation uniquement (graine 42, intensité 3), éclairages modifiés ; moyenne par catégorie puis sur les catégories. F1, rappel et FPR avec la limite recalibrée (B3).

## Couches du réseau (Vanilla)

| Réglage | Variante | AUROC | F1 | Rappel | FPR | Patchs |
|---|---|---|---|---|---|---|
| layer2 | Vanilla | 0.873 | 0.840 | 0.824 | 0.237 | 15 872 |
| layer3 | Vanilla | 0.916 | 0.864 | 0.846 | 0.187 | 3 968 |
| layer2+layer3 | Vanilla | 0.932 | 0.893 | 0.888 | 0.209 | 15 872 |

## Taille du coreset, avec et sans B1 (même nombre de patchs)

| Réglage | Variante | AUROC | F1 | Rappel | FPR | Patchs |
|---|---|---|---|---|---|---|
| 1 % | Vanilla | 0.927 | 0.886 | 0.863 | 0.149 | 1 587 |
| 1 % | B1 | 0.924 | 0.870 | 0.879 | 0.289 | 1 587 |
| 10 % | Vanilla | 0.932 | 0.893 | 0.888 | 0.209 | 15 872 |
| 10 % | B1 | 0.955 | 0.894 | 0.892 | 0.222 | 15 872 |
| 25 % | Vanilla | 0.928 | 0.899 | 0.902 | 0.230 | 39 680 |
| 25 % | B1 | 0.954 | 0.906 | 0.906 | 0.209 | 39 680 |

## Nombre d'images cibles pour estimer l'alignement B2

| Réglage | Variante | AUROC | F1 | Rappel | FPR | Patchs |
|---|---|---|---|---|---|---|
| n = 1 | B2-AdaBN | 0.786 | 0.587 | 0.534 | 0.101 | 15 872 |
| n = 5 | B2-AdaBN | 0.890 | 0.836 | 0.805 | 0.256 | 15 872 |
| n = 10 | B2-AdaBN | 0.878 | 0.817 | 0.788 | 0.232 | 15 872 |
| n = 20 | B2-AdaBN | 0.898 | 0.840 | 0.817 | 0.244 | 15 872 |
| toutes | B2-AdaBN | 0.895 | 0.843 | 0.828 | 0.268 | 15 872 |
| n = 1 | B2-CORAL | 0.658 | 0.414 | 0.431 | 0.195 | 15 872 |
| n = 5 | B2-CORAL | 0.870 | 0.740 | 0.728 | 0.227 | 15 872 |
| n = 10 | B2-CORAL | 0.898 | 0.746 | 0.743 | 0.230 | 15 872 |
| n = 20 | B2-CORAL | 0.936 | 0.871 | 0.867 | 0.256 | 15 872 |
| toutes | B2-CORAL | 0.952 | 0.908 | 0.932 | 0.304 | 15 872 |

## B1 avec une seule famille d'augmentation (moyenne sur les 5 familles d'éclairage testées)

| Réglage | Variante | AUROC | F1 | Rappel | FPR | Patchs |
|---|---|---|---|---|---|---|
| brightness | B1 | 0.956 | 0.912 | 0.918 | 0.239 | 15 872 |
| contrast | B1 | 0.946 | 0.906 | 0.901 | 0.207 | 15 872 |
| gamma | B1 | 0.932 | 0.902 | 0.913 | 0.271 | 15 872 |
| color_temperature | B1 | 0.930 | 0.893 | 0.882 | 0.220 | 15 872 |
| shading | B1 | 0.947 | 0.906 | 0.907 | 0.224 | 15 872 |

## B1 sans une famille d'augmentation (moyenne sur les 5 familles d'éclairage testées)

| Réglage | Variante | AUROC | F1 | Rappel | FPR | Patchs |
|---|---|---|---|---|---|---|
| sans brightness | B1 | 0.935 | 0.902 | 0.901 | 0.252 | 15 872 |
| sans contrast | B1 | 0.935 | 0.873 | 0.889 | 0.252 | 15 872 |
| sans gamma | B1 | 0.936 | 0.901 | 0.865 | 0.182 | 15 872 |
| sans color_temperature | B1 | 0.962 | 0.928 | 0.934 | 0.212 | 15 872 |
| sans shading | B1 | 0.961 | 0.924 | 0.935 | 0.174 | 15 872 |

## B1 famille par famille (AUROC sous la famille testée)

| Famille testée | Vanilla | B1 (5 familles) | B1 (cette famille seule) | B1 (sans cette famille) | Δ avec | Δ sans |
|---|---|---|---|---|---|---|
| Luminosité | 0.925 | 0.949 | 0.951 | 0.935 | 0.024 | 0.010 |
| Contraste | 0.927 | 0.956 | 0.958 | 0.935 | 0.030 | 0.009 |
| Gamma | 0.929 | 0.941 | 0.943 | 0.936 | 0.011 | 0.007 |
| Temp. de couleur | 0.966 | 0.959 | 0.952 | 0.962 | -0.007 | -0.004 |
| Ombrage | 0.915 | 0.972 | 0.962 | 0.961 | 0.057 | 0.046 |

Écart moyen à Vanilla : 0.023 avec la famille testée dans les augmentations, 0.013 sans.
