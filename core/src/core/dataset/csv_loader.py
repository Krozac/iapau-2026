import pandas as pd

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .dataset import Dataset
from .image_record import ImageRecord, ImageModality


class CSVDatasetLoader:

    REQUIRED_COLUMNS = {
        "classe",
        "ordre",
        "famille",
        "genre",
        "espece",
        "lot",
        "individu",
        "piece",
        "dossier",
        "sous_dossier",
        "nom_image",
    }

    COLUMN_MAPPING = {
        "classe": "class_name",
        "ordre": "order",
        "famille": "family",
        "genre": "genus",
        "espece": "species",
        "lot": "lot",
        "individu": "individual",
        "piece": "piece",
        "grossissement": "magnification",
        "vitesse_obturation_(s)": "exposure_time",
        "angle_illumination": "illumination_angle",
        "ouverture": "aperture",
    }

    def __init__(self):
        self.errors = []

    @staticmethod
    def _clean_value(value: Any):

        if pd.isna(value):
            return None

        if isinstance(value, str):
            value = value.strip()

            if not value:
                return None

        return value

    @staticmethod
    def _normalise_magnification(value):

        if value is None:
            return None

        return (
            str(value)
            .strip()
            .lower()
            .replace("×", "x")
            .replace(" ", "")
        )

    @staticmethod
    def _normalise_exposure(value):

        if value is None:
            return None

        # Preserve fractions such as 1/4 as strings
        return str(value).strip()

    def _build_record(
        self,
        row,
        images_root,
        row_number,
    ):

        values = {
            key: self._clean_value(value)
            for key, value in row.items()
        }

        dossier = values.get("dossier")
        subfolder = values.get("sous_dossier")
        filename = values.get("nom_image")

        if not dossier or not subfolder or not filename:
            raise ValueError(
                "Missing dossier, sous_dossier or nom_image"
            )

        relative_path = (
            Path(str(dossier))
            / str(subfolder)
            / str(filename)
        )

        # The modality is defined by the dossier column
        modality_name = str(dossier).strip().lower()

        try:
            modality = ImageModality(modality_name)
        except ValueError:
            raise ValueError(
                f"Unknown image modality: {dossier}"
            )

        metadata = {
            key: values.get(key)
            for key in values
        }

        record_data = {
            "image_path": (
                Path(images_root) / relative_path
            ),
            "relative_path": relative_path,
            "filename": str(filename),
            "modality": modality,

            "lot": int(values["lot"]),
            "individual": int(values["individu"]),
            "piece": (
                str(values["piece"])
                if values.get("piece") is not None
                else None
            ),

            "magnification": self._normalise_magnification(
                values.get("grossissement")
            ),

            "exposure_time": self._normalise_exposure(
                values.get("vitesse_obturation_(s)")
            ),

            "illumination_angle": values.get(
                "angle_illumination"
            ),

            "aperture": values.get("ouverture"),

            "class_name": values.get("classe"),
            "order": values.get("ordre"),
            "family": values.get("famille"),
            "genus": values.get("genre"),
            "species": values.get("espece"),

            "raw_metadata": metadata,
        }

        try:
            return ImageRecord.model_validate(record_data)

        except ValidationError as exc:
            raise ValueError(
                f"Invalid metadata: {exc}"
            ) from exc

    def load(
        self,
        csv_path,
        images_root,
    ):

        csv_path = Path(csv_path).resolve()
        images_root = Path(images_root).resolve()

        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)

        if not images_root.is_dir():
            raise NotADirectoryError(images_root)

        dataframe = pd.read_csv(
            csv_path,
            encoding="utf-8-sig",
            sep=None,
            engine="python",
            dtype={"piece": "string", "vitesse_obturation_(s)": "string"},
        )

        # Normalise CSV headers.
        dataframe.columns = [
            str(column).strip().lower()
            for column in dataframe.columns
        ]

        missing_columns = (
            self.REQUIRED_COLUMNS - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                "Missing required CSV columns: "
                + ", ".join(sorted(missing_columns))
            )

        records = []
        self.errors = []

        for index, row in dataframe.iterrows():

            row_number = index + 2

            try:
                record = self._build_record(
                    row.to_dict(),
                    images_root,
                    row_number,
                )

                records.append(record)

            except Exception as exc:

                self.errors.append({
                    "row": row_number,
                    "error": str(exc),
                })

        dataset = Dataset(
            records=records,
            images_root=images_root,
            source_csv=csv_path,
        )

        dataset.validate()

        return dataset
