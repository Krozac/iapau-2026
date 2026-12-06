# Données d’entraînement et modèles NACRE

Ce dossier contient les modèles d’identification et, après un réentraînement, les fichiers de configuration et de suivi associés. Cette documentation décrit uniquement les données d’entraînement et la production des modèles.

## Format du jeu de données

L’entraînement utilise un jeu exporté par NACRE. Le dossier de données doit contenir :

- `manifest.csv`, qui associe chaque image à son archive NPZ, à son individu, à son grossissement et à ses étiquettes taxonomiques ;
- `dataset_config.json`, qui décrit les filtres appliqués et leurs paramètres ;
- `micro/` avec les archives NPZ des images micro.

Chaque archive NPZ utilisée doit contenir l’image originale recadrée selon la ROI du jeu (`original`), les cartes calculées pour les filtres sélectionnés et, si nécessaire, `metadata_json` pour décoder les cartes quantifiées. L’entraînement s’appuie sur les filtres déjà exportés : il ne recalcule pas les cartes du jeu.

Les champs taxonomiques utilisés comme cibles sont `classe`, `ordre` et `famille`. Le manifeste doit aussi fournir `individual_id` et `magnification`. Les lignes sans étiquette pour un niveau donné sont exclues de l’entraînement de ce niveau.

## Réentraîner les modèles

Depuis la racine du dépôt, lancez le script avec le chemin du jeu exporté :

```powershell
python scripts/train_filtered_models.py --data nacre_training_dataset --out models/combined
```

Par défaut, le script utilise tous les filtres micro déclarés dans `dataset_config.json`. Pour choisir les filtres à combiner, passez leurs noms :

```powershell
python scripts/train_filtered_models.py --data chemin/vers/jeu --filters gabor lbp --out models/gabor_lbp
```

Les filtres disponibles dépendent des cartes présentes dans le jeu. Les noms actuellement pris en charge sont `gabor`, `lbp`, `laws` et `structure_tensor`. Pour n’en utiliser qu’un seul, `--filter lbp` reste accepté.

Le script lit `manifest.csv`, charge les archives indiquées et extrait jusqu’à 24 patches déterministes de 256 × 256 pixels par image. Il résume les cartes de chaque filtre sur ces patches. Les images sont ensuite regroupées par individu et par grossissement afin qu’un individu ne fournisse qu’un exemple moyen par grossissement. Un classifieur est entraîné séparément pour chaque niveau taxonomique et chaque grossissement disposant d’au moins deux étiquettes distinctes.

## Fichiers générés

Le dossier indiqué avec `--out` contient :

- `combined_classe.joblib`, `combined_ordre.joblib` et `combined_famille.joblib` pour une combinaison de plusieurs filtres ; le préfixe correspond au nom du filtre lorsqu’un seul filtre est utilisé ;
- `inference_config.json`, avec les noms et paramètres exacts des filtres, la ROI, la taille et le nombre de patches ainsi que la graine de tirage. La page Identification lit cette configuration pour reprendre le même traitement ;
- `dataset_config.json`, avec la provenance du jeu, les filtres retenus et les classifieurs effectivement produits ;
- `training_recap.json`, avec un récapitulatif de l’entraînement ;
- `codecarbon_<date>.csv`, avec les mesures d’émissions enregistrées par CodeCarbon pendant l’exécution.

L’application Identification attend les trois fichiers `.joblib` et `inference_config.json` dans le même dossier de modèle. Pour utiliser un nouveau modèle, sélectionnez ce dossier dans la page Identification.

CodeCarbon est une dépendance du paquet `nacre-core`. Après ajout ou mise à jour de la dépendance, installez le paquet depuis le dépôt avec :

```powershell
python -m pip install -e core
```
