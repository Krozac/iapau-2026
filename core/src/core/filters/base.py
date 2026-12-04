from abc import ABC, abstractmethod
import numpy as np


class BaseFilter(ABC):

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        pass

    def __call__(self, image: np.ndarray) -> np.ndarray:

        self._validate_input(image)

        result = self.apply(image)

        if not isinstance(result, np.ndarray):
            raise TypeError(
                "Filter output must be a numpy array"
            )

        if result.shape[:2] != image.shape[:2]:
            raise ValueError(
                f"{self.name} changed spatial dimensions"
            )

        if not np.isfinite(result).all():
            raise ValueError(
                f"{self.name} produced invalid values"
            )

        return result.astype(np.float32)

    @staticmethod
    def _validate_input(image: np.ndarray):

        if not isinstance(image, np.ndarray):
            raise TypeError(
                "Input must be a numpy array"
            )

        if image.ndim not in (2, 3):
            raise ValueError(
                "Expected grayscale (H,W) "
                "or color (H,W,C) image"
            )

        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError(
                "Color images must have 3 channels"
            )

        if image.size == 0:
            raise ValueError("Empty image")
