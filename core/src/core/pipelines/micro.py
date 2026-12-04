from pathlib import Path

from ..preprocessing.loader import ImageLoader
from ..preprocessing.pipeline import FilterPipeline
from ..preprocessing.storage import FeatureStore


class MicroImagePipeline:

    def __init__(
        self, filters, output_dir, experiment="micro",
        loader=None, save_visualizations=False, save_montage=False,
        use_cache=True, compress=True, write_manifest=True,
    ):
        self.pipeline = FilterPipeline(filters)
        self.loader = loader or ImageLoader()
        self.store = FeatureStore(
            output_dir, experiment, compress=compress,
            write_manifest=write_manifest,
        )
        self.save_visualizations = bool(save_visualizations)
        self.save_montage = bool(save_montage)
        self.use_cache = bool(use_cache)

    def process_record(self, record, images_root, extra_metadata=None):
        if record.modality.value != "micro":
            raise ValueError(f"{record.filename} is not a micro image")

        image_path = Path(images_root) / record.relative_path
        image = self.loader.load(str(image_path))

        metadata = {
            "modality": "micro",
            "filename": record.filename,
            "relative_path": record.relative_path.as_posix(),
            "lot": record.lot,
            "individual": record.individual,
            "individual_id": record.individual_id,
            "piece": record.piece,
            "zone": record.zone,
            "magnification": record.magnification,
            "illumination_angle": record.illumination_angle,
            "exposure_time": record.exposure_time,
            "aperture": record.aperture,
            "taxonomy": record.taxonomy,
            **(extra_metadata or {}),
        }

        features = self.pipeline.process_and_store(
            image=image,
            source_path=record.relative_path,
            store=self.store,
            metadata=metadata,
            use_cache=self.use_cache,
            save_visualizations=self.save_visualizations,
            save_montage=self.save_montage,
        )
        return {
            "record": record,
            "image_shape": image.shape,
            "features": features,
            "archive": self.store.get_path(record.relative_path),
        }

    def process(self, records, images_root, progress_callback=None):
        records = list(records)
        if not records:
            raise ValueError("No micro images were selected")
        if any(record.modality.value != "micro" for record in records):
            raise ValueError("MicroImagePipeline accepts only micro records")

        results, errors = [], []
        for index, record in enumerate(records, start=1):
            try:
                results.append(self.process_record(record, images_root))
                status = "success"
            except Exception as exc:
                errors.append({
                    "source": str(record.relative_path),
                    "error": str(exc),
                })
                status = "error"
            if progress_callback:
                progress_callback(index, len(records), record, status)

        return {
            "pipeline": "micro",
            "total": len(records),
            "processed": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors,
        }
