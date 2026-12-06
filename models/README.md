# Entraînement et mesures des modèles NACRE

Ce document décrit le format des jeux d’entraînement, la création des modèles et les mesures de consommation et de précision disponibles. Les mesures d’inférence ci-dessous sont un relevé expérimental ; elles ne constituent pas une estimation universelle pour toutes les machines ou tous les jeux.

## Données d’entraînement

L’entraînement utilise un jeu exporté par NACRE. Le dossier doit contenir :

- `manifest.csv`, qui associe les images à leurs archives NPZ, individus, grossissements et étiquettes taxonomiques ;
- `dataset_config.json`, qui décrit les filtres appliqués et leurs paramètres ;
- les archives NPZ des images micro, référencées dans le manifeste.

Chaque archive utilisée doit contenir l’image originale recadrée selon la ROI du jeu (`original`), les cartes calculées pour les filtres sélectionnés et, si nécessaire, `metadata_json` pour décoder les cartes quantifiées. L’entraînement s’appuie sur les filtres déjà exportés : il ne recalcule pas les cartes du jeu.

Les cibles sont `classe`, `ordre` et `famille`. Le manifeste doit aussi fournir `individual_id` et `magnification`. Les lignes sans étiquette pour un niveau donné sont exclues de l’entraînement de ce niveau.

## Réentraîner

Depuis la racine du dépôt :

```powershell
python scripts/train_filtered_models.py --data nacre_training_dataset --out models/combined
```

Par défaut, tous les filtres micro déclarés dans `dataset_config.json` sont combinés. Pour en sélectionner certains :

```powershell
python scripts/train_filtered_models.py --data chemin/vers/jeu --filters gabor lbp --out models/gabor_lbp
```

Les filtres actuellement pris en charge sont `gabor`, `lbp`, `laws` et `structure_tensor`. Pour n’en utiliser qu’un, `--filter lbp` reste accepté.

Le script lit `manifest.csv` et charge les archives indiquées. Pour chaque image, il extrait jusqu’à 24 patches déterministes de 256 × 256 pixels et résume les cartes de chaque filtre sur ces patches. Les images sont regroupées par individu et grossissement : un individu fournit un exemple moyen par grossissement. Un classifieur est entraîné séparément pour chaque niveau taxonomique et chaque grossissement disposant d’au moins deux étiquettes distinctes.

### Fichiers produits et suivi CodeCarbon

Le dossier indiqué avec `--out` contient les trois fichiers `.joblib`, `inference_config.json`, `dataset_config.json`, `training_recap.json` et un fichier `codecarbon_<date>.csv`.

`inference_config.json` conserve les noms et paramètres des filtres, la ROI, la taille et le nombre de patches ainsi que la graine de tirage. La page Identification lit cette configuration pour reprendre le même traitement. `training_recap.json` résume le jeu, les filtres, les classifieurs créés et les émissions estimées. Le CSV CodeCarbon contient les mesures détaillées de l’exécution, notamment l’énergie consommée, la durée et les émissions lorsque ces champs sont disponibles. Ces valeurs concernent l’exécution d’entraînement complète, y compris le chargement des archives et le calcul des caractéristiques à partir des cartes exportées.

CodeCarbon est une dépendance de `nacre-core`. Installez ou mettez à jour les dépendances depuis la racine du dépôt avec :

```powershell
python -m pip install -e core
```

L’application Identification attend les trois fichiers `.joblib` et `inference_config.json` dans le même dossier de modèle. Sélectionnez ce dossier dans la page Identification.

## Consommation à l’identification

Le relevé ci-dessous compare les quatre modèles présents dans le dépôt. Les mêmes dix images micro ont été utilisées pour chacun : elles ont été tirées au hasard avec la graine 0 dans `dataset_etudiants/micro`, couvrent neuf individus et les trois grossissements. Il s’agit des images suivantes :

```text
lot18_ind1/P2g_18-1a_4_200x200
lot04_ind1/P2b_4-1a_7_200x500
lot10_ind1/P2b_10-1a_4_200x200
lot11_ind4/P2b_11-4a_7_200x1500
lot09_ind2/P2b_9-2a_9_200x500
lot07_ind1/P2g_7-1a_6_200x200
lot03_ind1/P2g_3-1a_6_200x500
lot17_ind1/P2g_17-1d_4_200x1500
lot03_ind2/P2g_3-2a_5_200x200
lot13_ind1/P2g_13-1c_2_200x500
```

Chaque modèle a tourné dans son propre processus, sur un cœur. La lecture et le recadrage sont inclus ; une image de chauffe a été exécutée mais n’est pas comptée. Les quatre modèles du dépôt passent par `core.identification.predict_individual`, comme dans l’application. La machine de mesure était un Intel i7-12700H sous Windows, avec CodeCarbon 3.3.3 en mode `process` et le mix électrique français.

| Modèle | CPU par image | Énergie CPU estimée par image | Énergie CodeCarbon par image | CO₂ CodeCarbon par image | 981 images : CPU / CodeCarbon | Classe sur les 10 images : juste / « je ne sais pas » / faux |
|---|---:|---:|---:|---:|---:|---:|
| gabor | 0,81 s | 0,74 mWh | 10,0 mWh | 0,42 mg | 0,73 Wh / 9,8 Wh | 5 / 0 / 5 |
| lbp | 0,18 s | 0,17 mWh | 2,1 mWh | 0,09 mg | 0,16 Wh / 2,0 Wh | 8 / 0 / 2 |
| tenseur | 0,18 s | 0,17 mWh | 2,2 mWh | 0,09 mg | 0,16 Wh / 2,2 Wh | 6 / 0 / 4 |
| laws | 1,09 s | 1,00 mWh | 13,0 mWh | 0,54 mg | 0,98 Wh / 12,8 Wh | 7 / 0 / 3 |

Deux estimations d’énergie sont reportées :

- **CPU × 3,3 W** : temps CPU mesuré multiplié par la part d’un cœur dans la puissance nominale du processeur (45 W pour 14 cœurs). C’est une estimation basse qui ne compte pas la mémoire.
- **CodeCarbon** : sur ce PC Windows, CodeCarbon ne lit pas la consommation électrique réelle du processeur. Il l’estime à partir de la puissance nominale et de la charge, et ajoute la mémoire. Cette estimation était environ 13 fois supérieure à l’estimation CPU × 3,3 W ; le classement des modèles est resté le même.
- Le CO₂ est calculé par CodeCarbon avec le mix électrique français, environ 41 g CO₂/kWh.

La colonne « juste / je ne sais pas / faux » n’est **pas une mesure de précision** : ces images ont servi à l’entraînement et une image isolée ne représente pas le vote de toutes les images d’un individu.

Ces mesures d’inférence sont distinctes du suivi CodeCarbon produit lors d’un réentraînement. Les fichiers `codecarbon_<date>.csv` et `training_recap.json` dans le dossier du modèle entraîné permettent de consulter les valeurs de cet entraînement ; ils ne mesurent pas l’identification.

## Précision sur des individus jamais vus

Les scores fournis sont des précisions équilibrées par individu :

- **Un individu retiré** : le modèle est entraîné sur les autres individus, puis prédit l’individu retiré.
- **Lot entier retiré** : test plus exigeant sur une séance de prise de vue non vue à l’entraînement.

| Modèle | Classe | Ordre | Famille | Classe (lot retiré) | Ordre (lot retiré) | Famille (lot retiré) |
|---|---:|---:|---:|---:|---:|---:|
| gabor | 0,97 | 0,79 | 0,79 | 0,93 | 0,80 | 0,86 |
| lbp | 0,82 | 0,75 | 0,84 | 0,82 | 0,89 | 1,00 |
| tenseur | 0,82 | 0,67 | 0,79 | 0,78 | 0,69 | 0,93 |
| laws | 0,85 | 0,78 | 0,83 | 0,85 | 0,84 | 0,93 |
| *hasard* | *0,50* | *0,25* | *0,33* | *0,50* | *0,33* | *0,50* |

Le jeu comptait 27 individus. Une erreur modifie un score d’environ cinq points.

**Limite importante : ces scores ont été mesurés sur une version précédente des modèles**, entraînée avec le code historique (`modeles_nacre/entrainer.py`) sur un jeu restreint à 4 ordres (Lepetellida, Pteriida, Trochida, Veneroida) et 3 familles (Haliotidae, Pteriidae, Veneridae). Ils doivent être mesurés à nouveau pour les modèles actuels.

## Modèles actuels

D’après leurs fichiers `training_recap.json`, les quatre modèles du dépôt ont été entraînés sur 27 individus (981 images, 979 pour lbp) et apprennent :

- **classe** : Bivalve, Gasteropode ;
- **ordre** : Lepetellida, Ostreida, Pectinida, Pteriida, Trochida, Unionoida, Veneroida ;
- **famille** : Anomiidae, Calliostomatidae, Haliotidae, Margaritiferidae, Pteriidae, Trochidae, Veneridae, ainsi que `Inconnu`, qui est donc une réponse possible du modèle de famille.

Avec 7 ordres et 8 familles, le hasard se situe vers 0,14 pour l’ordre et 0,13 pour la famille.


### Consommation à l’entraînement

Relevés CodeCarbon des fichiers `codecarbon_<date>.csv` de chaque dossier :

| Modèle | Durée | Énergie | CO₂ |
|---|---:|---:|---:|
| gabor | 417 s | 14,0 Wh | 0,58 g |
| lbp | 52 s | 1,5 Wh | 0,06 g |
| tenseur | 145 s | 4,4 Wh | 0,18 g |
| laws | 512 s | 15,8 Wh | 0,65 g |
