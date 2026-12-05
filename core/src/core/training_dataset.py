"""Write the shared metadata for a combined micro and macro dataset export."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import platform

from .dataset_export import DatasetExporter, TAXONOMY_FIELDS, _package_version
from .pipelines.macro import MacroSeriesPipeline


def _filter_configuration(filters):
    result = {}
    for image_filter in filters:
        result[image_filter.name] = {
            key: value for key, value in vars(image_filter).items()
            if key != "name" and not key.startswith("_")
        }
    return result


def write_combined_dataset_metadata(
    output_dir,
    micro_result,
    macro_result,
    selected_records,
    micro_filters,
    macro_filters,
    source_csv=None,
    roi_config=None,
    macro_max_dimension=1600,
):
    """Create one root manifest/config/taxonomy/README for both modalities."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    micro_result = micro_result or {"results": [], "failed": 0}
    macro_result = macro_result or {"results": [], "failed": 0}

    # DatasetExporter remains usable on its own; when used as a component here,
    # its modality-local summary files are replaced by the combined root files.
    micro_dir = root / "micro"
    for name in ("manifest.csv", "taxonomy_mapping.json", "dataset_config.json", "README.txt"):
        path = micro_dir / name
        if path.exists():
            path.unlink()

    macro_groups = MacroSeriesPipeline.group_records(
        [r for r in selected_records if r.modality.value == "macro"]
    )
    successful_macro = {
        item["series_id"]: item for item in macro_result.get("results", [])
    }
    successful_macro_records = [
        record
        for series_id in successful_macro
        for record in macro_groups.get(series_id, [])
    ]
    micro_items = micro_result.get("results", [])
    successful_micro_records = [item["record"] for item in micro_items]
    successful_records = successful_micro_records + successful_macro_records

    columns = [
        "archive", "modality", "series_id", "source_relative_path", "filename",
        "lot", "individual", "individual_id", "piece", "sample_id",
        "magnification", "illumination_angle", "exposure_time", "aperture",
        "classe", "ordre", "famille", "genre", "espece",
    ]
    taxonomy_columns = {
        "classe": "class_name", "ordre": "order", "famille": "family",
        "genre": "genus", "espece": "species",
    }

    def row_for(record, archive, series_id=""):
        row = {
            "archive": Path(archive).as_posix(),
            "modality": record.modality.value,
            "series_id": series_id,
            "source_relative_path": record.relative_path.as_posix(),
            "filename": record.filename,
            "lot": record.lot,
            "individual": record.individual,
            "individual_id": record.individual_id,
            "piece": record.piece,
            "sample_id": record.sample_id,
            "magnification": record.magnification,
            "illumination_angle": record.illumination_angle,
            "exposure_time": record.exposure_time,
            "aperture": record.aperture,
        }
        row.update({column: getattr(record, field) for column, field in taxonomy_columns.items()})
        return row

    manifest_path = root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for item in micro_items:
            archive = Path("micro") / Path(item["archive"]).resolve().relative_to(micro_dir)
            writer.writerow(row_for(item["record"], archive))
        for series_id, item in successful_macro.items():
            archive = Path(item["archive"]).resolve().relative_to(root)
            for record in macro_groups.get(series_id, []):
                writer.writerow(row_for(record, archive, series_id))

    taxonomy_mapping = DatasetExporter._taxonomy_mapping(successful_records)
    (root / "taxonomy_mapping.json").write_text(
        json.dumps(taxonomy_mapping, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    modality_counts = {
        "micro_images": len(successful_micro_records),
        "macro_images": len(successful_macro_records),
        "macro_series": len(successful_macro),
    }
    configuration = {
        "format": "nacre-training-dataset",
        "format_version": "2.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "modalities": [
            modality for modality, count in (
                ("micro", modality_counts["micro_images"]),
                ("macro", modality_counts["macro_images"]),
            ) if count
        ],
        "counts": modality_counts,
        "failed_count": {
            "micro_images": micro_result.get("failed", 0),
            "macro_series": macro_result.get("failed", 0),
        },
        "layout": {
            "micro": "micro/samples/<source path>.npz (one archive per image)",
            "macro": "macro/series/<sample_id>/features.npz (one archive per series)",
        },
        "filters": {
            "micro": _filter_configuration(micro_filters),
            "macro": _filter_configuration(macro_filters),
        },
        "micro_preprocessing": {"roi_crop": roi_config or {}},
        "macro_preprocessing": {
            "max_dimension": macro_max_dimension,
            "resize_interpolation": "area",
            "archive_compression": False,
        },
        "taxonomy_fields": list(TAXONOMY_FIELDS),
        "taxonomy_mapping_file": "taxonomy_mapping.json",
        "manifest_file": "manifest.csv",
        "source_csv_name": Path(source_csv).name if source_csv else None,
        "software": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy"),
            "scikit_image": _package_version("scikit-image"),
            "tifffile": _package_version("tifffile"),
            "imagecodecs": _package_version("imagecodecs"),
        },
    }
    (root / "dataset_config.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    readme = """JEU DE DONNÉES D’ENTRAÎNEMENT NACRE

Organisation
- micro/ : archives NPZ, une par image micro, avec l’image originale et les cartes de caractéristiques calculées.
- macro/ : archives NPZ, une par série d’acquisition (échantillon), avec la pile d’images et les cartes de caractéristiques.
- manifest.csv : index commun des images sources et de leurs archives. Pour le macro, plusieurs lignes peuvent pointer vers la même archive de série.
- dataset_config.json : filtres, paramètres de prétraitement, comptages et informations de provenance.
- taxonomy_mapping.json : correspondance déterministe entre les étiquettes taxonomiques et leurs indices.

Utilisation du manifeste
La colonne archive donne le chemin relatif de l’archive NPZ depuis ce dossier. Les colonnes classe, ordre, famille, genre et espèce contiennent les étiquettes taxonomiques lorsqu’elles sont disponibles. Une archive macro contient toutes les images de la série associée ; la colonne series_id identifie cette série.

Traitement macro
Les cartes sont calculées sur les images redimensionnées à la taille maximale configurée dans l’application. La forme originale, la forme traitée et le facteur de réduction sont enregistrés dans metadata_json de chaque archive. L’estimation des normales suppose un modèle lambertien et des éclairages dans un même plan ; la composante perpendiculaire au plan est supposée nulle.

Les archives macro ne sont pas compressées afin de réduire le temps d’écriture. Les fichiers peuvent donc être volumineux. Les fichiers images d’origine et le CSV source ne sont pas copiés dans ce dossier.
"""
    (root / "README.txt").write_text(readme, encoding="utf-8")

    return {
        "dataset_dir": root,
        "manifest": manifest_path,
        "config": root / "dataset_config.json",
        "taxonomy_mapping": root / "taxonomy_mapping.json",
        "readme": root / "README.txt",
        "counts": modality_counts,
    }
