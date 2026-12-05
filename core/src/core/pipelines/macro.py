from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import cv2

from ..dataset.image_record import ImageModality
from ..filters.macro.base import BaseSeriesFilter
from ..preprocessing.loader import ImageLoader
from ..preprocessing.storage import FeatureStore


@dataclass(frozen=True)
class MacroSeries:
    """All exposures acquired from one physical macro sample/piece."""

    series_id: str
    records: tuple
    images: np.ndarray
    angles: np.ndarray
    exposure_times_seconds: np.ndarray
    apertures: np.ndarray
    metadata: dict

    @property
    def unique_angles(self):
        return np.unique(self.angles)


def _exposure_to_seconds(value):
    """Parse CSV shutter strings such as '1/30' or numeric seconds."""
    if value is None or str(value).strip() == "":
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(Fraction(str(value).strip()))
    except (ValueError, ZeroDivisionError):
        return float(value)


class MacroSeriesPipeline:
    """Process multi-angle macro acquisitions as series, not isolated images."""

    def __init__(
        self,
        filters,
        output_dir,
        experiment="macro",
        loader=None,
        save_visualizations=False,
        use_cache=False,
        expected_angles=None,
        max_dimension=None,
        compress=True,
    ):
        self.filters = list(filters)
        if not self.filters:
            raise ValueError("No macro series filters were selected")
        names = [f.name for f in self.filters]
        if len(names) != len(set(names)):
            raise ValueError("Macro filter names must be unique")

        self.loader = loader or ImageLoader()
        self.store = FeatureStore(output_dir, experiment, compress=compress)
        if max_dimension is not None and int(max_dimension) < 1:
            raise ValueError("max_dimension must be a positive integer or None")
        self.max_dimension = None if max_dimension is None else int(max_dimension)
        self.save_visualizations = bool(save_visualizations)
        self.use_cache = bool(use_cache)
        self.expected_angles = (
            None if expected_angles is None
            else tuple(sorted(float(a) for a in expected_angles))
        )

    @staticmethod
    def group_records(records):
        """Group by physical sample; repeated angles are valid exposure brackets."""
        groups = {}
        for record in records:
            if record.modality != ImageModality.MACRO:
                raise ValueError(
                    f"MacroSeriesPipeline received non-macro record: {record.filename}"
                )
            groups.setdefault(record.sample_id, []).append(record)

        ordered = {}
        for sample_id, group in groups.items():
            # Stable, deterministic order: angle, exposure duration, aperture,
            # then relative path. Unknown acquisition values sort last.
            group = sorted(
                group,
                key=lambda r: (
                    float(r.illumination_angle),
                    _exposure_to_seconds(r.exposure_time)
                    if np.isfinite(_exposure_to_seconds(r.exposure_time))
                    else float("inf"),
                    float(r.aperture) if r.aperture is not None else float("inf"),
                    r.relative_path.as_posix(),
                ),
            )

            # Flag exact duplicate acquisition configurations, but do not reject
            # repeated angles: those are expected when exposure varies.
            configurations = []
            for record in group:
                configurations.append((
                    float(record.illumination_angle),
                    _exposure_to_seconds(record.exposure_time),
                    float(record.aperture) if record.aperture is not None else np.nan,
                ))
            seen = set()
            duplicates = []
            for config in configurations:
                key = tuple(None if not np.isfinite(v) else round(float(v), 10)
                            for v in config)
                if key in seen:
                    duplicates.append(key)
                seen.add(key)
            if duplicates:
                raise ValueError(
                    f"Macro series {sample_id} contains duplicate angle/exposure/"
                    f"aperture configurations: {duplicates[:5]}"
                )

            ordered[sample_id] = group
        return ordered

    def _build_series(self, series_id, records, images_root, progress_callback=None,
                      series_index=1, total_series=1):
        image_stack = None
        reference_shape = None

        for image_index, record in enumerate(records, start=1):
            path = Path(images_root) / record.relative_path
            image = self.loader.load(str(path))
            if reference_shape is None:
                reference_shape = image.shape
            elif image.shape != reference_shape:
                raise ValueError(
                    f"Macro series {series_id} has inconsistent image dimensions: "
                    f"{reference_shape} vs {image.shape} ({record.filename})"
                )
            height, width = image.shape[:2]
            scale = 1.0
            if self.max_dimension is not None and max(height, width) > self.max_dimension:
                scale = self.max_dimension / max(height, width)
                target_size = (max(1, round(width * scale)), max(1, round(height * scale)))
                image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
            if image_stack is None:
                image_stack = np.empty(
                    (len(records), *image.shape), dtype=np.float32,
                )
            image_stack[image_index - 1] = image
            if progress_callback:
                progress_callback(
                    series_index, total_series, series_id,
                    f"Chargement {image_index}/{len(records)} : {record.filename}"
                    + (f" (réduite à {image.shape[1]}×{image.shape[0]})" if scale < 1 else ""),
                )

        angles = np.asarray(
            [float(r.illumination_angle) for r in records], dtype=np.float32
        )
        exposure_seconds = np.asarray(
            [_exposure_to_seconds(r.exposure_time) for r in records],
            dtype=np.float32,
        )
        apertures = np.asarray(
            [float(r.aperture) if r.aperture is not None else np.nan
             for r in records],
            dtype=np.float32,
        )

        unique_angles = sorted(float(a) for a in np.unique(angles))
        if self.expected_angles is not None and tuple(unique_angles) != self.expected_angles:
            raise ValueError(
                f"Macro series {series_id} has unique angles {unique_angles}; "
                f"expected {list(self.expected_angles)}"
            )

        first = records[0]
        metadata = {
            "modality": "macro",
            "sample_id": first.sample_id,
            "lot": first.lot,
            "individual": first.individual,
            "individual_id": first.individual_id,
            "piece": first.piece,
            "angles_degrees_per_image": angles.tolist(),
            "unique_angles_degrees": unique_angles,
            "exposure_times_original": [r.exposure_time for r in records],
            "exposure_times_seconds": exposure_seconds.tolist(),
            "apertures": apertures.tolist(),
            "source_files": [r.relative_path.as_posix() for r in records],
            "taxonomy": first.taxonomy,
            "image_count": len(records),
            "angle_count": len(unique_angles),
            "original_image_shape": list(reference_shape),
            "processed_image_shape": list(image_stack[0].shape),
            "resize_scale": float(image_stack.shape[2] / reference_shape[1]),
            "max_dimension": self.max_dimension,
        }

        return MacroSeries(
            series_id=series_id,
            records=tuple(records),
            images=image_stack,
            angles=angles,
            exposure_times_seconds=exposure_seconds,
            apertures=apertures,
            metadata=metadata,
        )

    def process_series(self, series_id, records, images_root, progress_callback=None,
                       series_index=1, total_series=1):
        series = self._build_series(
            series_id, records, images_root, progress_callback,
            series_index, total_series,
        )
        features = {}
        for series_filter in self.filters:
            if progress_callback:
                progress_callback(
                    series_index, total_series, series_id,
                    f"Calcul du filtre {series_filter.name}",
                )
            outputs = series_filter(series)
            overlap = set(features).intersection(outputs)
            if overlap:
                raise ValueError(f"Duplicate macro feature keys: {sorted(overlap)}")
            features.update(outputs)

        if progress_callback:
            progress_callback(series_index, total_series, series_id, "Écriture du fichier NPZ")
        archive = self.store.save_series(
            series_id=Path("series") / series_id,
            images=series.images,
            features=features,
            metadata=series.metadata,
        )
        if self.save_visualizations:
            self.store.save_series_visualizations(
                Path("series") / series_id, series.images, features
            )

        return {
            "series_id": series_id,
            "record_count": len(records),
            "unique_angles": series.unique_angles.copy(),
            "features": features,
            "archive": archive,
        }

    def process(self, records, images_root, progress_callback=None):
        groups = self.group_records(records)
        if not groups:
            raise ValueError("No macro images were selected")

        results, errors = [], []
        total = len(groups)
        for index, (series_id, group) in enumerate(groups.items(), start=1):
            try:
                results.append(self.process_series(
                    series_id, group, images_root, progress_callback, index, total,
                ))
                status = "success"
            except Exception as exc:
                errors.append({"series_id": series_id, "error": str(exc)})
                status = "error"
            if progress_callback:
                progress_callback(index, total, series_id, status)

        return {
            "pipeline": "macro",
            "total": total,
            "processed": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors,
        }
