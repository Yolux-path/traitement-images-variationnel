# Traitement d'images par approches variationnelles

Débruitage, déconvolution et inpainting en Python (NumPy). TP de groupe, M1 Modélisation et Simulation Numérique, Université de Bordeaux, 2026 ; groupe : Younes Bouhoreira, M'Hamed Soilihi, Lucas Stepanova.

## Méthode

On cherche l'image $u$ qui minimise

$$J_\lambda(u) = \frac{\lambda}{2}\|Au - f\|^2 + \sum_x \phi(\|\nabla u(x)\|)$$

avec $f$ l'image observée et $A$ l'identité (débruitage), une convolution par un noyau gaussien (déconvolution) ou un masque (inpainting). Plus $\lambda$ est grand, plus $u$ reste proche des données.

- **Tikhonov**, $\phi(\xi) = \xi^2/2$ : descente de gradient, et solution exacte par TFD (bords périodiques) ou DCT (bords de Neumann).
- **Variation totale lissée**, $\phi(\xi) = \sqrt{\xi^2 + \varepsilon^2}$ : descente de gradient à pas fixe.
- **Deux régularisations non convexes** $\phi_1$, $\phi_2$, comparées à la TV.
- Gradient et divergence discrets aux différences finies avec bords de Neumann, vérifiés par des tests d'adjonction.

## Résultats

Image `cameraman` (256×256), bruit gaussien de graine fixée.

### Débruitage (σ = 30)

Tikhonov retire le bruit mais floute les contours :

![Débruitage Tikhonov](figures/debruitage_tikhonov.png)

La TV garde des contours nets (zones plates « en aplats » quand λ est trop petit) :

![Débruitage TV](figures/debruitage_tv.png)

λ optimal (minimisant le RMSE) sur une grille de valeurs, selon le niveau de bruit :

| σ | Tikhonov : λ_opt | RMSE | TV : λ_opt | RMSE |
|---:|---:|---:|---:|---:|
| 10 | 8,13 | 8,1 | 0,188 | 5,9 |
| 20 | 2,45 | 12,4 | 0,071 | 9,1 |
| 30 | 1,34 | 15,1 | 0,043 | 11,4 |
| 50 | 0,55 | 18,6 | 0,016 | 15,1 |

La TV fait mieux que Tikhonov à tous les niveaux de bruit, et λ_opt diminue quand le bruit augmente :

![λ optimal selon le bruit](figures/lambda_opt_bruit.png)

À σ = 30, avec λ et ε réglés pour chacune, la TV (RMSE 11,4 à λ_opt = 0,043 ; 11,5 à λ = 0,04 sur la grille plus grossière de cette comparaison) et $\phi_2$ (11,4) sont à égalité, devant $\phi_1$ (12,2).

### Déconvolution TV

Flou gaussien 7×7 (écart type 5) puis bruit σ = 5 ; RMSE de l'image observée : 21,0. Le meilleur compromis est λ ≈ 2 (RMSE 14,3) ; à λ = 20 le bruit est amplifié (RMSE 23,8).

![Déconvolution TV](figures/deconvolution_tv.png)

### Inpainting TV

Les barreaux de la cage sont retirés par le masque et la TV comble les zones manquantes :

![Inpainting TV](figures/inpainting_tv.png)

## Contenu

- `TP2.ipynb` : le notebook complet, exécuté (questions, code, figures, commentaires).
- `notebook_export/TP2_notebook.py` : export `.py` du notebook, régénéré à chaque commit.
- `TP2_questions_papier.tex` / `.pdf` : réponses aux questions théoriques.
- `TP2_python_empty.py` : squelette fourni avec le sujet.
- `images/` : images et masques d'entrée ; `figures/` : figures de ce README, extraites du notebook.

## Lancer

```sh
pip install numpy scipy matplotlib pillow jupyter
jupyter notebook TP2.ipynb
```

Hook d'export (une fois, après le clone) :

```sh
ln -s ../../hooks/pre-commit .git/hooks/pre-commit
```
