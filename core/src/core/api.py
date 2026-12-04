from pathlib import Path

from .preprocessing.loader import ImageLoader
from .preprocessing.pipeline import FilterPipeline
from .preprocessing.storage import FeatureStore
from .preprocessing.config import load_config, build_filters


SUPPORTED_FORMATS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
}


def process_image(
    image_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    experiment: str,
    metadata: dict | None = None,
    data_root: str | Path | None = None,
):
    image_path = Path(image_path)

    config = load_config(config_path)

    loader = ImageLoader()
    filters = build_filters(config)
    pipeline = FilterPipeline(filters)

    store = FeatureStore(
        root=output_dir,
        experiment=experiment,
    )

    image = loader.load(str(image_path))

    if data_root is not None:
        source_path = image_path.relative_to(Path(data_root))
    else:
        source_path = Path(image_path.name)

    features = pipeline.process_and_store(
        image=image,
        source_path=source_path,
        store=store,
        metadata=metadata or {},
    )

    return {
        "original_shape": image.shape,
        "features": features,
        "source": str(image_path),
    }


def process_directory(
    input_dir: str | Path,
    config_path: str | Path,
    output_dir: str | Path,
    experiment: str,
    metadata: dict | None = None,
    recursive: bool = True,
    progress_callback=None,
):
    input_dir = Path(input_dir)

    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    iterator = input_dir.rglob("*") if recursive else input_dir.glob("*")

    image_paths = sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS
    )

    if not image_paths:
        raise ValueError(f"No supported images found in {input_dir}")

    config = load_config(config_path)

    loader = ImageLoader()
    filters = build_filters(config)
    pipeline = FilterPipeline(filters)

    store = FeatureStore(
        root=output_dir,
        experiment=experiment,
    )

    results = []
    errors = []

    total = len(image_paths)

    for index, image_path in enumerate(image_paths, start=1):

        try:
            image = loader.load(str(image_path))

            features = pipeline.process_and_store(
                image=image,
                source_path=image_path.relative_to(input_dir),
                store=store,
                metadata={
                    **(metadata or {}),
                    "source_name": image_path.name,
                },
            )

            results.append({
                "source": str(image_path),
                "original_shape": image.shape,
                "features": features,
            })

            status = "success"

        except Exception as exc:
            errors.append({
                "source": str(image_path),
                "error": str(exc),
            })

            status = "error"

        if progress_callback is not None:
            progress_callback(
                index,
                total,
                image_path,
                status,
            )

    return {
        "experiment": experiment,
        "total": total,
        "processed": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors,
    }
