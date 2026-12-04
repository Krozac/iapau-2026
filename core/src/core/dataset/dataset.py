from collections import defaultdict
from pathlib import Path

from .image_record import ImageRecord, ImageModality
from .validator import DatasetValidator, ValidationReport


class Dataset:

    def __init__(
        self,
        records: list[ImageRecord],
        images_root: str | Path,
        source_excel: str | Path | None = None,
    ):

        self.records = records
        self.images_root = Path(images_root).resolve()

        self.source_excel = (
            Path(source_excel).resolve()
            if source_excel is not None
            else None
        )

        self.validation_report: ValidationReport | None = None

    def validate(self):

        validator = DatasetValidator()

        self.validation_report = validator.validate(
            self.records,
            images_root=self.images_root,
        )

        return self.validation_report

    @property
    def micro_images(self):

        return [
            record for record in self.records
            if record.modality == ImageModality.MICRO
        ]

    @property
    def macro_images(self):

        return [
            record for record in self.records
            if record.modality == ImageModality.MACRO
        ]

    def get_individuals(self):

        individuals = {}

        for record in self.records:

            individuals[record.individual_id] = {
                "lot": record.lot,
                "individual": record.individual,
                "individual_id": record.individual_id,
            }

        return list(individuals.values())

    def get_images(
        self,
        modality=None,
        lot=None,
        individual=None,
        piece=None,
        magnification=None,
        illumination_angle=None,
    ):

        results = self.records

        if modality is not None:

            modality = ImageModality(modality)

            results = [
                record for record in results
                if record.modality == modality
            ]

        if lot is not None:
            results = [
                record for record in results
                if record.lot == lot
            ]

        if individual is not None:
            results = [
                record for record in results
                if record.individual == individual
            ]

        if piece is not None:
            results = [
                record for record in results
                if record.piece == piece
            ]

        if magnification is not None:
            results = [
                record for record in results
                if record.magnification == magnification
            ]

        if illumination_angle is not None:
            results = [
                record for record in results
                if record.illumination_angle == illumination_angle
            ]

        return results

    def get_micro_zones(
        self,
        lot,
        individual,
        piece=None,
    ):

        images = self.get_images(
            modality=ImageModality.MICRO,
            lot=lot,
            individual=individual,
            piece=piece,
        )

        zones = defaultdict(list)

        for record in images:
            zones[record.zone].append(record)

        return dict(zones)

    def get_reflectance_series(
        self,
        lot,
        individual,
    ):

        images = self.get_images(
            modality=ImageModality.MACRO,
            lot=lot,
            individual=individual,
        )

        return sorted(
            images,
            key=lambda record: (
                record.illumination_angle
                if record.illumination_angle is not None
                else -1
            ),
        )

    def get_image_path(self, record: ImageRecord):

        return self.images_root / record.relative_path

    def get_taxonomy(self, lot, individual):

        images = self.get_images(
            lot=lot,
            individual=individual,
        )

        if not images:
            return None

        return images[0].taxonomy

    def summary(self):

        return {
            "total_images": len(self.records),
            "micro_images": len(self.micro_images),
            "macro_images": len(self.macro_images),
            "individuals": len(self.get_individuals()),
        }
