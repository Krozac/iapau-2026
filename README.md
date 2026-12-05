# iapau-2026

Application de bureau pour charger un catalogue d’images, sélectionner des images et exporter des caractéristiques de texture pour l’entraînement de modèles.

## Démarrage en mode développement

Depuis la racine du dépôt, créez et activez un environnement virtuel, puis installez les dépendances et lancez l’application :

```bash
python -m venv .venv
```

Activation de l’environnement :

```powershell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Installation et lancement (environnement activé) :

```bash
python -m pip install -e core
python -m pip install -r desktop/requirements.txt
python desktop/main.py
```

## Utilisation

1. Dans **Jeu de données**, choisissez le fichier CSV des métadonnées et le dossier racine contenant les images, puis chargez le jeu de données. Le CSV référence les images ; l’application ne les copie pas.
2. Dans **Catalogue**, utilisez les filtres pour réduire la liste : **Type** (micro ou macro), **Lot** et **Individu** filtrent les métadonnées correspondantes ; **Grossissement** s’applique aux images micro ; **Éclairage** (angle) aux images macro ; **Temps de pose** aux images qui en renseignent un. « Tous » n’applique aucun critère. Sélectionnez les lignes voulues, ou toutes les images visibles.
3. Dans **Filtres**, activez les descripteurs souhaités. Gabor mesure les textures à différentes fréquences et orientations ; LBP décrit les motifs locaux ; le tenseur de structure caractérise les orientations et variations locales ; Laws mesure l’énergie de texture. Pour le macro, les descripteurs d’iridescence résument la couleur et la réflectance selon l’angle, et l’estimation des normales produit une carte d’orientation de surface.
4. Dans **Analyse**, choisissez un dossier de destination et lancez l’export. Les images micro et macro sélectionnées sont traitées séparément : le micro donne un jeu de données avec étiquettes ; le macro regroupe les acquisitions par échantillon et exporte un NPZ par série. Pour accélérer le macro, la taille maximale des images traitées est réglable (1 600 pixels par défaut) ; la taille d’origine et le facteur de réduction sont conservés dans les métadonnées. Les aperçus PNG sont facultatifs.

Les paramètres de prétraitement, dont le recadrage ROI micro par défaut, sont dans [`configs/filters.yaml`](configs/filters.yaml). Le réglage de stockage contrôle la taille et la précision des cartes de caractéristiques : `uint8` et `float16` réduisent la précision, tandis que `float32` la conserve. L’estimation des normales suppose un modèle lambertien et des éclairages dans un même plan ; les métadonnées actuelles ne décrivent pas leur azimut, donc la composante normale perpendiculaire à ce plan est supposée nulle. Il faut au moins trois angles distincts pour ce calcul.

## Licence

Ce projet est distribué sous licence MIT. Voir [LICENSE](LICENSE).
