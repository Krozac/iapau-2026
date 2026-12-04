from pathlib import Path
from collections import Counter

from pydantic import ValidationError

from .image_record import ImageRecord


class ValidationReport:

    def __init__(self):

        self.errors = []
        self.warnings = []

    @property
    def is_valid(self):
        return len(self.errors) == 0

    def add_error(self, message):
        self.errors.append(message)

    def add_warning(self, message):
        self.warnings.append(message)

    def summary(self):

        return {
            "valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
        }


class DatasetValidator:

    def validate(self, records, images_root=None):

        report = ValidationReport()

        if not records:
            report.add_error("Dataset contains no image records")
            return report

        paths = []

        for index, record in enumerate(records):

            if not isinstance(record, ImageRecord):
                report.add_error(
                    f"Record {index} is not an ImageRecord"
                )
                continue

            paths.append(record.relative_path.as_posix())

            if images_root is not None:

                image_path = (
                    Path(images_root) / record.relative_path
                )

                if not image_path.is_file():
                    report.add_error(
                        f"Image not found: {image_path}"
                    )

        counts = Counter(paths)

        for path, count in counts.items():

            if count > 1:
                report.add_error(
                    f"Duplicate image reference: {path} "
                    f"({count} occurrences)"
                )

        micro = [
            record for record in records
            if record.modality.value == "micro"
        ]

        macro = [
            record for record in records
            if record.modality.value == "macro"
        ]

        if not micro:
            report.add_warning(
                "No micro images found"
            )

        if not macro:
            report.add_warning(
                "No macro images found"
            )

        expected_magnifications = {
            "200x200",
            "200x500",
            "200x1500",
        }

        found_magnifications = {
            record.magnification.lower().replace("×", "x")
            for record in micro
            if record.magnification
        }

        missing_magnifications = (
            expected_magnifications - found_magnifications
        )

        if missing_magnifications:
            report.add_warning(
                "Missing micro magnifications: "
                + ", ".join(sorted(missing_magnifications))
            )

        # Check macro illumination angles
        found_angles = {
            record.illumination_angle
            for record in macro
            if record.illumination_angle is not None
        }

        if macro and len(found_angles) < 10:
            report.add_warning(
                f"Only {len(found_angles)} distinct illumination "
                "angles found in the macro dataset"
            )

        return report