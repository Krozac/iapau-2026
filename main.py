
from pathlib import Path

from src.preprocessing.loader import ImageLoader
from src.preprocessing.pipeline import FilterPipeline
from src.preprocessing.storage import FeatureStore
from src.preprocessing.config import load_config, build_filters


# Paths
CONFIG_PATH = Path("configs/filters.yaml")
DATA_ROOT = Path("data/raw")
IMAGE_PATH = DATA_ROOT / "3.png"

EXPERIMENT = "gabor_lbp_v001"


# 1. Load configuration
config = load_config(CONFIG_PATH)


# 2. Initialize components
loader = ImageLoader()

filters = build_filters(config)
pipeline = FilterPipeline(filters)

store = FeatureStore(
    root="data/processed",
    experiment=EXPERIMENT,
)


# 3. Load image
image = loader.load(str(IMAGE_PATH))


# 4. Process and store
features = pipeline.process_and_store(
    image=image,
    source_path=IMAGE_PATH.relative_to(DATA_ROOT),
    store=store,
    metadata={
        "individual": 1,
        "magnification": "unknown",
    },
)


# 5. Inspect results
print("Original:", image.shape)

for name, feature_map in features.items():
    print(f"{name}: {feature_map.shape}")
