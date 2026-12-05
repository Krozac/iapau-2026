import numpy as np

from .base import BaseSeriesFilter


class PlanarNormalFilter(BaseSeriesFilter):

    name = "normals"

    def apply(self, series):
        images = np.asarray(series.images, dtype=np.float32)
        if images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("Normal estimation requires RGB macro images")
        angles = np.asarray(series.angles, dtype=np.float64)
        if np.unique(angles).size < 3:
            raise ValueError("Normal estimation requires at least three distinct angles")

        radians = np.deg2rad(angles)
        design = np.column_stack((
            np.ones(len(angles)), np.sin(radians), np.cos(radians),
        ))
        if np.linalg.matrix_rank(design) < 3:
            raise ValueError("Illumination angles do not span enough directions for a normal estimate")

        weights = np.linalg.pinv(design)
        height, width = images.shape[1:3]
        coefficients = np.zeros((3, height, width), dtype=np.float32)
        for index, image in enumerate(images):
            luminance = (0.2126 * image[..., 0] + 0.7152 * image[..., 1]
                         + 0.0722 * image[..., 2])
            coefficients += weights[:, index, None, None].astype(np.float32) * luminance
        nx = coefficients[1]
        nz = coefficients[2]
        magnitude = np.hypot(nx, nz)
        safe = np.maximum(magnitude, 1e-8)
        normal = np.stack((nx / safe, np.zeros_like(nx), nz / safe), axis=-1)
        normal[magnitude <= 1e-8] = (0.0, 0.0, 1.0)
        residual_sq = np.zeros((height, width), dtype=np.float32)
        for index, image in enumerate(images):
            luminance = (0.2126 * image[..., 0] + 0.7152 * image[..., 1]
                         + 0.0722 * image[..., 2])
            fitted = (coefficients[0] + design[index, 1] * coefficients[1]
                      + design[index, 2] * coefficients[2])
            residual_sq += (luminance - fitted) ** 2
        residual = np.sqrt(residual_sq / len(angles))
        return {
            "normal_xyz": normal,
            "albedo_proxy": magnitude,
            "fit_rmse": residual,
        }
