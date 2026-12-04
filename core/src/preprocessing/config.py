from pathlib import Path
import yaml

from src.filters.gabor import GaborFilter
from src.filters.lbp import LBPFilter


def load_config(config_path: str | Path) -> dict:
    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    return config


def build_filters(config: dict) -> list:
    filters = []

    if "gabor" in config:
        filters.append(
            GaborFilter(**config["gabor"])
        )

    if "lbp" in config:
        filters.append(
            LBPFilter(**config["lbp"])
        )

    return filters
