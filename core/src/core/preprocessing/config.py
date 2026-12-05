from pathlib import Path
import yaml

from ..filters.gabor import GaborFilter
from ..filters.base import BaseFilter
from ..filters.lbp import LBPFilter
from ..filters.structure_tensor import StructureTensorFilter
from ..filters.laws import LawsTextureFilter

def load_config(config_path: str | Path) -> dict:
    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    return config


def build_filters(config: dict) -> list[BaseFilter]:
    filters: list[BaseFilter] = []

    if "gabor" in config:
        filters.append(
            GaborFilter(**config["gabor"])
        )

    if "lbp" in config:
        filters.append(
            LBPFilter(**config["lbp"])
        )

    if "structure_tensor" in config:
        filters.append(
            StructureTensorFilter(
                **config["structure_tensor"]
            )
        )

    if "laws" in config:
        filters.append(
            LawsTextureFilter(
                **config.get("laws", {})
            )
        )

    return filters
