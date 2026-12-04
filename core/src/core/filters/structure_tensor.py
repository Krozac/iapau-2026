import numpy as np

from skimage.color import rgb2gray
from skimage.feature import structure_tensor

from .base import BaseFilter


class StructureTensorFilter(BaseFilter):

    def __init__(self, sigma=1.0, epsilon=1e-8):
        super().__init__("structure_tensor")

        if sigma <= 0:
            raise ValueError("sigma must be greater than 0")

        self.sigma = float(sigma)
        self.epsilon = float(epsilon)

    def apply(self, image):

        # Convert RGB to grayscale
        if image.ndim == 3:
            gray = rgb2gray(image)

        elif image.ndim == 2:
            gray = image

        else:
            raise ValueError(
                "Structure Tensor expects a 2D grayscale "
                "or 3D RGB image"
            )

        gray = gray.astype(np.float32)

        Axx, Axy, Ayy = structure_tensor(
            gray,
            sigma=self.sigma,
            order="rc",
        )

        discriminant = np.sqrt(
            (Axx - Ayy) ** 2 + 4 * Axy ** 2
        )

        lambda1 = 0.5 * (Axx + Ayy + discriminant)
        lambda2 = 0.5 * (Axx + Ayy - discriminant)

        theta = 0.5 * np.arctan2(
            2 * Axy,
            Axx - Ayy,
        )

        coherence = discriminant / (
            Axx + Ayy + self.epsilon
        )

        # Gradient energy
        energy = lambda1 + lambda2

        # Encode orientation without angular discontinuities
        orientation_cos = np.cos(2 * theta)
        orientation_sin = np.sin(2 * theta)

        return np.stack(
            [
                coherence,
                energy,
                orientation_cos,
                orientation_sin,
            ],
            axis=-1,
        ).astype(np.float32)
