
import cv2
import numpy as np


class ImageLoader:

    def __init__(self, normalize=True):
        self.normalize = normalize

    def load(self, image_path: str) -> np.ndarray:
        image = cv2.imread(
            image_path,
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        if image.ndim == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2RGB
                )
            elif image.shape[2] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2RGBA
                )
                image = image[:, :, :3]
            else:
                raise ValueError(
                    f"Unsupported channel count: {image.shape[2]}"
                )

        if image.dtype == np.uint8:
            scale = 255.0
        elif image.dtype == np.uint16:
            scale = 65535.0
        else:
            raise ValueError(
                f"Unsupported image dtype: {image.dtype}"
            )

        image = image.astype(np.float32)

        if self.normalize:
            image /= scale

        return image

    def load_grayscale(self, image_path: str) -> np.ndarray:
        image = cv2.imread(
            image_path,
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        if image.ndim == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2GRAY
                )
            elif image.shape[2] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2GRAY
                )
            else:
                raise ValueError(
                    f"Unsupported channel count: {image.shape[2]}"
                )

        if image.dtype == np.uint8:
            scale = 255.0
        elif image.dtype == np.uint16:
            scale = 65535.0
        else:
            raise ValueError(
                f"Unsupported image dtype: {image.dtype}"
            )

        image = image.astype(np.float32)

        if self.normalize:
            image /= scale

        return image
