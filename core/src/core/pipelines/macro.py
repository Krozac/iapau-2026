from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..dataset.image_record import ImageModality
from ..preprocessing.loader import ImageLoader
from ..preprocessing.storage import FeatureStore


@dataclass(frozen=True)
class MacroSeries:

    series_id: str
    records: tuple
    images: np.ndarray
    angles: np.ndarray
    metadata: dict


class BaseSeriesFilter(ABC):

    name: str

    @abstractmethod
    def apply(self, series: MacroSeries) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def __call__(self, series):
        result = self.apply(series)
        if not isinstance(result, dict) or not result:
            raise TypeError(
                f"{self.name} must return a non-empty dict of feature arrays"
            )
        checked = {}
        for name, array in result.items():
            value = np.asarray(array, dtype=np.float32)
            if value.size == 0 or not np.isfinite(value).all():
                raise ValueError(f"{self.name}.{name} contains invalid values")
            checked[f"{self.name}_{name}"] = value
        return checked


class MacroSeriesPipeline:

    def __init__(
        self, filters, output_dir, experiment="macro", loader=None,
        save_visualizations=False, use_cache=False, expected_angles=None,
    ):
        self.filters = list(filters)
        if not self.filters:
            raise ValueError("No macro series filters were selected")
        names = [f.name for f in self.filters]
        if len(names) != len(set(names)):
            raise ValueError("Macro filter names must be unique")
        self.loader = loader or ImageLoader()
        self.store = FeatureStore(output_dir, experiment)
        self.save_visualizations = bool(save_visualizations)
        self.use_cache = bool(use_cache)
        self.expected_angles = expected_angles

    @staticmethod
    def group_records(records):
        groups = {}
        for record in records:
            if record.modality != ImageModality.MACRO:
                raise ValueError(
                    f"MacroSeriesPipeline received non-macro record: {record.filename}"
                )
            groups.setdefault(record.sample_id, []).append(record)

        ordered = {}
        for sample_id, group in groups.items():
            group = sorted(group, key=lambda r: r.illumination_angle)
            angles = [float(r.illumination_angle) for r in group]
            if len(angles) != len(set(angles)):
                raise ValueError(
                    f"Macro series {sample_id} has duplicate illumination angles"
                )
            ordered[sample_id] = group
        return ordered

    def _build_series(self, series_id, records, images_root):
        images = []
        reference_shape = None

        for record in records:
            path = Path(images_root) / record.relative_path
            image = self.loader.load(str(path))
            if reference_shape is None:
                reference_shape = image.shape
            elif image.shape != reference_shape:
                raise ValueError(
                    f"Macro series {series_id} has inconsistent image dimensions: "
                    f"{reference_shape} vs {image.shape} ({record.filename})"
                )
            images.append(image)

        angles = np.asarray(
            [float(record.illumination_angle) for record in records],
            dtype=np.float32,
        )

        if self.expected_angles is not None:
            expected = sorted(float(a) for a in self.expected_angles)
            actual = sorted(float(a) for a in angles)
            if actual != expected:
                raise ValueError(
                    f"Macro series {series_id} has angles {actual}; expected {expected}"
                )

        first = records[0]
        metadata = {
            "modality": "macro",
            "sample_id": first.sample_id,
            "lot": first.lot,
            "individual": first.individual,
            "individual_id": first.individual_id,
            "piece": first.piece,
            "angles_degrees": angles.tolist(),
            "exposure_times": [r.exposure_time for r in records],
            "apertures": [r.aperture for r in records],
            "source_files": [r.relative_path.as_posix() for r in records],
            "taxonomy": first.taxonomy,
        }
        return MacroSeries(
            series_id=series_id,
            records=tuple(records),
            images=np.stack(images, axis=0).astype(np.float32),
            angles=angles,
            metadata=metadata,
        )

    def process_series(self, series_id, records, images_root):
        series = self._build_series(series_id, records, images_root)
        features = {}
        for image_filter in self.filters:
            outputs = image_filter(series)
            overlap = set(features).intersection(outputs)
            if overlap:
                raise ValueError(f"Duplicate macro feature keys: {sorted(overlap)}")
            features.update(outputs)

        archive = self.store.save_series(
            series_id=Path("series") / series_id,
            images=series.images,
            features=features,
            metadata=series.metadata,
        )
        if self.save_visualizations:
            self.store.save_series_visualizations(
                Path("series") / series_id,
                series.images,
                features,
            )
        return {
            "series_id": series_id,
            "record_count": len(records),
            "angles": series.angles.copy(),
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
                results.append(self.process_series(series_id, group, images_root))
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
