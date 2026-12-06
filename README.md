<p align="center">
  <img src="desktop/assets/icons/nacre_logo.svg" alt="Logo NACRE" width="180">
</p>

<h1 align="center">NACRE — Analyse d’images</h1>

<p align="center">
  Application de bureau pour explorer des acquisitions micro et macro,
  calculer des descripteurs de texture et exporter des jeux de données
  reproductibles.
</p>

## Fonctionnalités

| Panneau | Description |
|---|---|
| <img src="desktop/assets/icons/database_icon.svg" alt="Icône Jeu de données" width="38"> **Jeu de données** | Charge un CSV de métadonnées et le dossier contenant les images référencées. Les images restent à leur emplacement d’origine. Le catalogue est validé au chargement. |
| <img src="desktop/assets/icons/gallery_icon.svg" alt="Icône Catalogue" width="38"> **Catalogue** | Parcourt les images, filtre par modalité, lot, individu, grossissement, angle d’éclairage et temps de pose, puis sélectionne les images à exporter. |
| <img src="desktop/assets/icons/filters_icon.svg" alt="Icône Filtres" width="38"> **Filtres** | Active les descripteurs micro et macro et règle leurs paramètres. Les filtres sont configurés séparément pour chaque modalité. |
| <img src="desktop/assets/icons/analyse_icon.svg" alt="Icône Analyse" width="38"> **Analyse** | Exporte les images sélectionnées et leurs cartes de caractéristiques. Le traitement macro regroupe les acquisitions par échantillon. |
| <img src="desktop/assets/icons/identify_icon.svg" alt="Icône temporaire Identification" width="38"> **Identification** | Charge un dossier de modèles et prédit la classe, l’ordre et la famille à partir d’une ou plusieurs images micro du même individu. |

## Descripteurs disponibles

### Microstructure

- **Gabor** — réponses de texture à plusieurs fréquences et orientations. Les valeurs par défaut utilisent les fréquences `0.05`, `0.15` et `0.25`, avec quatre orientations. Le mode couleur peut traiter l’image en niveaux de gris ou par canaux RGB.
- **LBP** — motifs binaires locaux. Les paramètres règlent le nombre de points, le rayon et la méthode (`default`, `ror`, `uniform` ou `nri_uniform`). Les valeurs LBP sont conservées sans perte quand elles tiennent en `uint8`.
- **Tenseur de structure** — cohérence, énergie et orientation locale, calculées avec le lissage `sigma`.
- **Lois de Laws** — énergies de texture calculées avec les masques de Laws et une fenêtre configurable. Le retrait de la moyenne locale est activé par défaut.

Le recadrage ROI micro est défini dans [`configs/filters.yaml`](configs/filters.yaml). Par défaut, il retire 90 px en haut, 130 px en bas et 170 px à droite ; des valeurs spécifiques par grossissement peuvent être ajoutées.

### Réflectance macro

Les images macro sont regroupées par échantillon et traitées comme une série d’éclairages :

- **Descripteurs d’iridescence** — calcule par pixel et par canal RGB la moyenne, l’écart-type, l’étendue, la modulation angulaire et sa phase. Il faut au moins deux angles distincts.
- **Carte des normales** — ajuste une réponse lambertienne dans le plan des éclairages et produit une normale, une estimation d’albédo et une erreur d’ajustement. Il faut au moins trois angles distincts qui couvrent suffisamment de directions.

Les images macro sont redimensionnées pour respecter la taille maximale réglée dans **Analyse** (1 600 px par défaut). Les NPZ macro ne sont pas compressés afin d’accélérer leur écriture.

## Export d’un jeu de données

Dans **Analyse**, choisissez un dossier de destination, un nom de jeu de données, le nombre de tâches parallèles et la taille maximale des images macro. Les aperçus PNG sont facultatifs.

L’export contient notamment :

- `manifest.csv` — chemins des archives, métadonnées d’acquisition et étiquettes taxonomiques ;
- `taxonomy_mapping.json` — correspondance entre les étiquettes taxonomiques et leurs indices ;
- `dataset_config.json` — filtres, prétraitements, comptages et informations de provenance ;
- `micro/samples/` — une archive NPZ par image micro ;
- `macro/series/` — une archive NPZ par série macro.

Les cartes continues peuvent être enregistrées en `float32`, `float16` ou `uint8`. `float32` conserve la précision calculée ; `float16` et `uint8` réduisent la précision. Les valeurs LBP sont stockées sans perte lorsque leur plage le permet.

## Identification avec les modèles fournis

Les dossiers actuels sont `models/gabor`, `models/lbp`, `models/tenseur-structure` et `models/laws`. Chacun contient les trois classifieurs `.joblib` (classe, ordre et famille), un `dataset_config.json` et un `inference_config.json`.

Dans le panneau **Identification**, chargez l’un de ces dossiers et sélectionnez une ou plusieurs images micro du même individu. Le recadrage et les paramètres du filtre viennent de la configuration du modèle. Le découpage en patches carrés est optionnel et désactivé par défaut ; ses paramètres sont enregistrés dans `inference_config.json`. Les prédictions sous le seuil de confiance configuré sont affichées comme « Je ne sais pas ».

**L’identification est expérimentale.** Les modèles sont entraînés avec [`scripts/train_filtered_models.py`](scripts/train_filtered_models.py), qui calcule les mêmes mesures que l’application (`core/identification.py`). Le réentraînement, la consommation et les limites des scores sont décrits dans [`models/README.md`](models/README.md). Les résultats doivent être interprétés et validés avec prudence.

## Installation et lancement

Python 3.10 ou plus récent est requis. Depuis la racine du dépôt, créez un environnement virtuel. Utilisez le même interpréteur pour installer les paquets et lancer l’application.

### Windows

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e core
python -m pip install -r desktop/requirements.txt
python desktop/main.py
```

### macOS et Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e core
python -m pip install -r desktop/requirements.txt
python desktop/main.py
```

Pour vérifier les annotations de types, installez mypy dans le même environnement avec `python -m pip install mypy`, puis lancez `mypy` à la racine du dépôt.

## Licence

Projet distribué sous licence MIT. Voir [`LICENSE`](LICENSE).
