# Modèles d'identification (classe, ordre, famille)

Utilisés par la page **Identification** du desktop, via `core.identification.IdentificationService`.

## Méthode, commune aux 5 modèles

On retire le bandeau du microscope, puis on découpe chaque image micro en 24 patches de 256 px
(tirage reproductible). On calcule quelques mesures par patch et on en fait la moyenne. Il y a une
régression logistique par grossissement. À l'entraînement, chaque coquillage compte pour une voix ;
à la prédiction, toutes ses images votent. Sous 60 % de confiance, le modèle répond « je ne sais pas ».
Aucun modèle pré-entraîné et aucune donnée extérieure.

| Modèle | Mesures | CPU par image |
|---|---|---|
| **fft** | spectre FFT radial (+ anisotropie pour la classe) | 0,09 s |
| gabor | `core.filters.gabor`, résumé invariant à la rotation | 0,73 s |
| lbp | `core.filters.lbp` (8 voisins, rayon 1), histogramme | 0,20 s |
| tenseur | `core.filters.structure_tensor` (sigma 1) | 0,19 s |
| laws | `core.filters.laws` (fenêtre 15) | 0,94 s |
| micro + macro | fft micro + couleur et spectre macro (30°, 40°, 50°) | ~0,7 s par photo |

## Scores (coquillages jamais vus, précision équilibrée)

| Modèle | Classe | Ordre | Famille | Classe (lot) | Ordre (lot) | Famille (lot) |
|---|---|---|---|---|---|---|
| **fft** | **1,00** | **0,92** | **0,95** | **1,00** | **0,94** | 0,93 |
| gabor | 0,97 | 0,79 | 0,79 | 0,93 | 0,80 | 0,86 |
| lbp | 0,82 | 0,75 | 0,84 | 0,82 | 0,89 | 1,00 |
| tenseur | 0,82 | 0,67 | 0,79 | 0,78 | 0,69 | 0,93 |
| laws | 0,85 | 0,78 | 0,83 | 0,85 | 0,84 | 0,93 |
| micro + macro | 2 bonnes réponses sur 5 | | | | | |

« 1 coquillage retiré » : le modèle apprend sur les 26 autres et prédit celui qu'on a retiré.
« Lot » : test plus dur, sur une séance de prise de vue jamais vue. Le mode automatique choisit,
pour chaque niveau, le meilleur score « 1 coquillage retiré » de `scores.csv`.

Classes apprises : Bivalve / Gastéropode ; 4 ordres (Lepetellida, Pteriida, Trochida, Veneroida) ;
3 familles (Haliotidae, Pteriidae, Veneridae). Une famille représentée par un seul coquillage ne peut
pas être apprise.

## Réentraîner

Les fichiers `.joblib` sont produits par `entrainer.py` du dossier `modeles_nacre` (même code de
mesures, vérifié identique à 1e-6 près). Ils ont été entraînés avec scikit-learn 1.9.
