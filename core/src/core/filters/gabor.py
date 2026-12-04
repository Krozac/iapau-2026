import numpy as np
from skimage.filters import gabor
from skimage.color import rgb2gray

from .base import BaseFilter


class GaborFilter(BaseFilter):

    def __init__(
        self,
        frequencies=(0.05, 0.15, 0.25),
        orientations=(
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ),
        color_mode="grayscale"
    ):

        super().__init__("gabor")

        self.frequencies = tuple(frequencies)
        self.orientations = tuple(orientations)
        self.color_mode = color_mode

        if color_mode not in ("grayscale", "channels"):
            raise ValueError(
                "color_mode must be grayscale or channels"
            )

    def apply(self, image):

        if image.ndim == 2:
            channels = [image]

        elif self.color_mode == "grayscale":
            channels = [rgb2gray(image)]

        else:
            channels = [
                image[:, :, 0],
                image[:, :, 1],
                image[:, :, 2]
            ]

        feature_maps = []

        for channel in channels:

            for frequency in self.frequencies:

                for theta in self.orientations:

                    real, imaginary = gabor(
                        channel,
                        frequency=frequency,
                        theta=theta
                    )

                    magnitude = np.hypot(
                        real,
                        imaginary
                    )

                    feature_maps.append(magnitude)

        return np.stack(feature_maps, axis=-1)
