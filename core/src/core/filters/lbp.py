import numpy as np
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern

from .base import BaseFilter


class LBPFilter(BaseFilter):

    def __init__(
        self,
        points=8,
        radius=1,
        method="uniform",
    ):
        super().__init__("lbp")

        self.points = points
        self.radius = radius
        self.method = method

        if points <= 0:
            raise ValueError("points must be greater than 0")

        if radius <= 0:
            raise ValueError("radius must be greater than 0")

        valid_methods = (
            "default",
            "ror",
            "uniform",
            "nri_uniform",
            "var",
        )

        if method not in valid_methods:
            raise ValueError(
                f"method must be one of {valid_methods}"
            )

    def apply(self, image):

        if image.ndim == 3:
            gray = rgb2gray(image)
        elif image.ndim == 2:
            gray = image
        else:
            raise ValueError(
                "LBP expects a 2D grayscale or 3D RGB image"
            )

        if np.issubdtype(gray.dtype, np.floating):
            gray = np.clip(gray, 0.0, 1.0)
            gray = (gray * 255).round().astype(np.uint8)
        else:
            gray = np.clip(gray, 0, 255).astype(np.uint8)

        lbp = local_binary_pattern(
            gray,
            P=self.points,
            R=self.radius,
            method=self.method,
        )

        return lbp.astype(np.float32)[..., np.newaxis]
