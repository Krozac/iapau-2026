from pathlib import Path

from core import process_image


CONFIG_PATH = Path("configs/filters.yaml")
DATA_ROOT = Path("data/raw")
IMAGE_PATH = DATA_ROOT / "3.png"

result = process_image(
    image_path=IMAGE_PATH,
    config_path=CONFIG_PATH,
    output_dir="data/processed",
    experiment="gabor_lbp_v001",
    data_root=DATA_ROOT,
    metadata={
        "individual": 1,
        "magnification": "unknown",
    },
)

print("Original:", result["original_shape"])

for name, feature_map in result["features"].items():
    print(f"{name}: {feature_map.shape}")