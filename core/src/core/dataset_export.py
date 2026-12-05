"""Build a self-contained, reproducible training dataset from processed images."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import os
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed

from .pipelines.micro import MicroImagePipeline


TAXONOMY_FIELDS = ("class", "order", "family", "genus", "species")


def _filter_configuration(filters):
    configuration = {}
    for image_filter in filters:
        params = {
            key: value
            for key, value in vars(image_filter).items()
            if key != "name" and not key.startswith("_")
        }
        configuration[image_filter.name] = params
    return configuration


def _package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _process_micro_record(task):
    """Top-level process worker; returns metadata only, never feature tensors."""
    index, record, images_root, filters, output_dir, compress, save_visualizations, use_cache, roi_config = task
    try:
        # Avoid nested BLAS/OpenMP thread pools when each image already has a
        # dedicated process. threadpoolctl is optional; the pipeline still works
        # without it.
        try:
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(limits=1)
        except ImportError:
            limiter = None

        pipeline = MicroImagePipeline(
            filters=filters,
            output_dir=output_dir,
            experiment="samples",
            save_visualizations=save_visualizations,
            save_montage=False,
            use_cache=use_cache,
            compress=compress,
            write_manifest=False,
            roi_config=roi_config,
        )
        item = pipeline.process_record(record, images_root)
        if limiter is not None:
            limiter.unregister() if hasattr(limiter, "unregister") else None
        return {
            "index": index,
            "record": record,
            "archive": str(item["archive"]),
            "image_shape": item["image_shape"],
            "error": None,
        }
    except Exception as exc:
        return {
            "index": index,
            "record": record,
            "archive": None,
            "image_shape": None,
            "error": str(exc),
        }


class DatasetExporter:
    """Process selected micro images and package arrays, labels and provenance.

    The output contains no original challenge images or source CSV. Each NPZ
    contains its source image array, selected filter maps and per-image metadata.
    """

    FORMAT_VERSION = "1.2"

    def __init__(
        self,
        output_dir,
        filters,
        save_visualizations=False,
        compress=True,
        use_cache=False,
        max_workers=4,
        roi_config=None,
    ):
        self.output_dir = Path(output_dir).resolve()
        self.filters = list(filters)
        self.save_visualizations = bool(save_visualizations)
        self.compress = bool(compress)
        self.use_cache = bool(use_cache)
        if max_workers is not None and int(max_workers) < 1:
            raise ValueError("max_workers must be at least 1 or None")
        self.max_workers = max_workers
        self.roi_config = dict(roi_config or {})

    @staticmethod
    def _taxonomy_mapping(records):
        mapping = {}
        for field in TAXONOMY_FIELDS:
            labels = sorted({
                str(getattr(record, {
                    "class": "class_name",
                    "order": "order",
                    "family": "family",
                    "genus": "genus",
                    "species": "species",
                }[field]))
                for record in records
                if getattr(record, {
                    "class": "class_name",
                    "order": "order",
                    "family": "family",
                    "genus": "genus",
                    "species": "species",
                }[field]) is not None
            })
            mapping[field] = {label: index for index, label in enumerate(labels)}
        return mapping

    def export(self, records, images_root, source_csv=None, progress_callback=None):
        records = list(records)
        if not records:
            raise ValueError("No images were selected for dataset export.")
        if any(record.modality.value != "micro" for record in records):
            raise ValueError(
                "Training dataset export currently supports micro images only. "
                "Select micro images; macro series export will be added separately."
            )
        if not self.filters:
            raise ValueError("Enable at least one micro filter before exporting.")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        samples_dir = self.output_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

        worker_count = self.max_workers or (os.cpu_count() or 1)
        worker_count = max(1, min(int(worker_count), len(records)))
        tasks = [
            (index, record, str(images_root), self.filters, str(self.output_dir),
             self.compress, self.save_visualizations, self.use_cache, self.roi_config)
            for index, record in enumerate(records)
        ]
        completed = []
        errors = []
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(_process_micro_record, task) for task in tasks]
            for finished, future in enumerate(as_completed(futures), start=1):
                item = future.result()
                if item["error"] is None:
                    completed.append(item)
                else:
                    errors.append({
                        "source": str(item["record"].relative_path),
                        "error": item["error"],
                    })
                if progress_callback:
                    progress_callback(
                        finished, len(records), item["record"],
                        "success" if item["error"] is None else "error",
                    )

        completed.sort(key=lambda item: item["index"])
        result = {
            "pipeline": "micro",
            "total": len(records),
            "processed": len(completed),
            "failed": len(errors),
            "results": [
                {"record": item["record"], "archive": Path(item["archive"]),
                 "image_shape": item["image_shape"]}
                for item in completed
            ],
            "errors": errors,
            "max_workers": worker_count,
        }
        successful_records = [item["record"] for item in result["results"]]
        manifest_path = self.output_dir / "manifest.csv"
        columns = [
            "archive", "source_relative_path", "filename", "modality",
            "lot", "individual", "individual_id", "piece", "sample_id",
            "magnification", "illumination_angle", "exposure_time", "aperture",
            "classe", "ordre", "famille", "genre", "espece",
        ]
        taxonomy_keys = {
            "classe": "class_name",
            "ordre": "order",
            "famille": "family",
            "genre": "genus",
            "espece": "species",
        }
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for item in result["results"]:
                record = item["record"]
                row = {
                    "archive": (Path("samples") / record.relative_path).with_suffix(".npz").as_posix(),
                    "source_relative_path": record.relative_path.as_posix(),
                    "filename": record.filename,
                    "modality": record.modality.value,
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
                row.update({
                    label: getattr(record, attr)
                    for label, attr in taxonomy_keys.items()
                })
                writer.writerow(row)

        taxonomy_mapping = self._taxonomy_mapping(successful_records)
        (self.output_dir / "taxonomy_mapping.json").write_text(
            json.dumps(taxonomy_mapping, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        config = {
            "dataset_id": str(uuid.uuid4()),
            "format": "nacre-training-dataset",
            "format_version": self.FORMAT_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "modality": "micro",
            "image_count": len(successful_records),
            "failed_count": result["failed"],
            "array_storage": "one NPZ per image; original + selected filter arrays + metadata_json",
            "archive_compression": self.compress,
            "archive_compression_method": "ZIP/DEFLATE" if self.compress else "none",
            "original_storage": "uint8; decode to normalized float32 by dividing by 255 when needed",
            "lbp_storage": "uint8 when values are finite integer codes in [0, 255], otherwise float32",
            "feature_storage": {
                image_filter.name: getattr(image_filter, "storage_dtype", "float32")
                for image_filter in self.filters
            },
            "quantization": "uint8 uses per-channel min/max affine quantization; metadata stores bounds for approximate reconstruction",
            "parallel_workers": worker_count,
            "visualization_pngs": self.save_visualizations,
            "filters": _filter_configuration(self.filters),
            "micro_preprocessing": {"roi_crop": self.roi_config},
            "taxonomy_fields": list(TAXONOMY_FIELDS),
            "taxonomy_mapping_file": "taxonomy_mapping.json",
            "manifest_file": "manifest.csv",
            "source_csv_name": Path(source_csv).name if source_csv else None,
            "software": {
                "nacre_format": self.FORMAT_VERSION,
                "python": __import__("platform").python_version(),
                "numpy": _package_version("numpy"),
                "scipy": _package_version("scipy"),
                "scikit_image": _package_version("scikit-image"),
                "pydantic": _package_version("pydantic"),
            },
        }
        (self.output_dir / "dataset_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        readme = """NACRE TRAINING DATASET

Contents
- samples/: one NPZ archive per successfully processed micro image
- manifest.csv: archive paths, acquisition metadata and taxonomy labels
- dataset_config.json: exact selected filter parameters and dataset provenance
- taxonomy_mapping.json: deterministic label-to-integer mappings

Each NPZ contains:
- original: losslessly stored uint8 source pixels for normalized 8-bit RGB inputs
- lbp: lossless uint8 when its codes are exactly representable
- continuous filter maps: configured uint8 (lossy per-channel quantization),
  float16 (reduced precision), or float32 (full computed precision)
- metadata_json: per-channel quantization bounds and encoding information
- metadata_json: per-image metadata and storage encodings

Archives use lossless ZIP/DEFLATE compression by default. Export processes
independent images in separate worker processes; the worker count is recorded
in dataset_config.json. FeatureStore.load() decodes uint8 originals back to normalized float32 and
reconstructs quantized features approximately by default. Direct NPZ readers
should use metadata_json to interpret stored dtypes and quantization bounds.

The manifest is the index for training. Use its archive column to locate NPZ
files and its classe/ordre/famille/genre/espece columns as supervised targets.

This export does not copy the original image files or the source CSV. It is
self-contained for training on the stored arrays and labels, but not for
re-running preprocessing from raw images.
"""
        (self.output_dir / "README.txt").write_text(readme, encoding="utf-8")

        result["dataset_dir"] = self.output_dir
        result["manifest"] = manifest_path
        result["config"] = self.output_dir / "dataset_config.json"
        return result
