from pathlib import Path

from .preprocessing.loader import ImageLoader
from .preprocessing.pipeline import FilterPipeline
from .preprocessing.storage import FeatureStore
from .preprocessing.config import load_config, build_filters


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