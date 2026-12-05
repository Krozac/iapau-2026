"""Per-pixel color and reflectance descriptors across a macro angle series."""

import numpy as np

from .base import BaseSeriesFilter


class IridescenceDescriptorFilter(BaseSeriesFilter):
    """Summarize how RGB reflectance changes over the acquired angles."""

    name = "iridescence"

    def apply(self, series):
        images = np.asarray(series.images, dtype=np.float32)
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Iridescence descriptors require RGB macro images")
        if len(images) < 2 or len(series.unique_angles) < 2:
            raise ValueError("At least two distinct illumination angles are required")

        # Accumulate one frame at a time to avoid creating full-series
        # temporaries for large TIFF acquisitions.
        angles = np.deg2rad(np.asarray(series.angles, dtype=np.float32))
        count = len(images)
        shape = images.shape[1:]
        total = np.zeros(shape, dtype=np.float32)
        total_sq = np.zeros(shape, dtype=np.float32)
        minimum = np.full(shape, np.inf, dtype=np.float32)
        maximum = np.full(shape, -np.inf, dtype=np.float32)
        weighted_cos = np.zeros(shape, dtype=np.float32)
        weighted_sin = np.zeros(shape, dtype=np.float32)
        cos_sum = float(np.cos(angles).sum())
        sin_sum = float(np.sin(angles).sum())
        for image, angle in zip(images, angles):
            total += image
            total_sq += image * image
            np.minimum(minimum, image, out=minimum)
            np.maximum(maximum, image, out=maximum)
            weighted_cos += image * np.cos(angle)
            weighted_sin += image * np.sin(angle)

        mean = total / count
        std = np.sqrt(np.maximum(total_sq / count - mean * mean, 0.0))
        span = maximum - minimum
        cos_component = 2.0 * (weighted_cos - mean * cos_sum) / count
        sin_component = 2.0 * (weighted_sin - mean * sin_sum) / count
        modulation = np.sqrt(cos_component ** 2 + sin_component ** 2)
        phase = np.arctan2(sin_component, cos_component)

        return {
            "mean_rgb": mean,
            "std_rgb": std,
            "range_rgb": span,
            "angular_modulation_rgb": modulation,
            "angular_phase_rgb": phase,
        }
