from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImageModality(str, Enum):
    MICRO = "micro"
    MACRO = "macro"


class ImageRecord(BaseModel):

    model_config = ConfigDict(
        extra="allow",
        validate_assignment=True,
    )

    image_path: Path
    relative_path: Path
    filename: str

    modality: ImageModality

    lot: int = Field(ge=1)
    individual: int = Field(ge=1)
    piece: str | None = None

    magnification: str | None = None
    zone: str | None = None

    illumination_angle: float | None = Field(
        default=None,
        ge=0,
        le=90,
    )
    exposure_time: str | None = None
    aperture: float | None = Field(default=None, gt=0)

    class_name: str | None = None
    order: str | None = None
    family: str | None = None
    genus: str | None = None
    species: str | None = None

    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_acquisition_metadata(self):

        if self.modality == ImageModality.MICRO:

            if self.magnification is None:
                raise ValueError(
                    "Micro images must have a magnification"
                )

        elif self.modality == ImageModality.MACRO:

            if self.illumination_angle is None:
                raise ValueError(
                    "Macro images must have an illumination angle"
                )

        return self

    @property
    def individual_id(self) -> str:
        return f"lot{self.lot:02d}_ind{self.individual}"

    @property
    def sample_id(self) -> str:
        if self.piece:
            return f"{self.individual_id}_piece{self.piece}"

        return self.individual_id

    @property
    def taxonomy(self) -> dict:

        return {
            "class": self.class_name,
            "order": self.order,
            "family": self.family,
            "genus": self.genus,
            "species": self.species,
        }
