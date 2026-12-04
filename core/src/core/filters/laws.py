import numpy as np

from scipy.ndimage import convolve, uniform_filter
from skimage.color import rgb2gray

from .base import BaseFilter


class LawsTextureFilter(BaseFilter):

    def __init__(
        self,
        window_size=15,
        remove_mean=True
    ):
        super().__init__("laws")

        if window_size < 1 or window_size % 2 == 0:
            raise ValueError(
                "window_size must be a positive odd integer"
            )

        self.window_size = int(window_size)
        self.remove_mean = bool(remove_mean)

        self.vectors = {
            "L5": np.array([1, 4, 6, 4, 1], dtype=np.float32),
            "E5": np.array([-1, -2, 0, 2, 1], dtype=np.float32),
            "S5": np.array([-1, 0, 2, 0, -1], dtype=np.float32),
            "W5": np.array([-1, 2, 0, -2, 1], dtype=np.float32),
            "R5": np.array([1, -4, 6, -4, 1], dtype=np.float32),
        }

        self.vectors = {
            name: vector / np.sum(np.abs(vector))
            for name, vector in self.vectors.items()
        }

        self.pairs = [
            (first, second)
            for first in self.vectors
            for second in self.vectors
        ]

    def apply(self, image):

        if image.ndim == 3:
            if image.shape[2] == 3:
                gray = rgb2gray(image)
            else:
                raise ValueError(
                    "LawsTextureFilter expects RGB or grayscale input"
                )

        elif image.ndim == 2:
            gray = image

        else:
            raise ValueError(
                "Input must be a 2D grayscale or 3D RGB image"
            )

        gray = gray.astype(np.float32)

        # Remove local average intensity to emphasize texture
        if self.remove_mean:
            local_mean = uniform_filter(
                gray,
                size=self.window_size,
                mode="reflect"
            )
            gray = gray - local_mean

        feature_maps = []

        for first, second in self.pairs:

            kernel = np.outer(
                self.vectors[first],
                self.vectors[second]
            )

            response = convolve(
                gray,
                kernel,
                mode="reflect"
            )

            energy = uniform_filter(
                np.abs(response),
                size=self.window_size,
                mode="reflect"
            )

            feature_maps.append(energy)

        return np.stack(
            feature_maps,
            axis=-1
        ).astype(np.float32)
