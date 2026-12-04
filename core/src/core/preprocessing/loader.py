import cv2
import numpy as np


class ImageLoader:

    def __init__(self, normalize=True):
        self.normalize = normalize

    def load(self, image_path: str) -> np.ndarray:

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = image.astype(np.float32)

        if self.normalize:
            image /= 255.0

        return image

    def load_grayscale(self, image_path: str) -> np.ndarray:

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        image = image.astype(np.float32)

        if self.normalize:
            image /= 255.0

        return image
