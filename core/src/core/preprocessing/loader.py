
import cv2
import numpy as np
import tifffile


class ImageLoader:

    def __init__(self, normalize=True):
        self.normalize = normalize

    @staticmethod
    def _read(image_path):
        """Read TIFF pixels without asking OpenCV to parse vendor metadata tags."""
        if str(image_path).lower().endswith((".tif", ".tiff")):
            image = tifffile.imread(image_path)
            # tifffile returns RGB TIFF channels in RGB order. Preserve this
            # fact for the conversion branches below.
            return image, True
        return cv2.imread(image_path, cv2.IMREAD_UNCHANGED), False

    def load(self, image_path: str) -> np.ndarray:
        image, is_tiff = self._read(image_path)

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        if image.ndim == 3:
            if image.shape[2] == 3 and not is_tiff:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2RGB
                )
            elif image.shape[2] == 4 and not is_tiff:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2RGBA
                )
                image = image[:, :, :3]
            elif image.shape[2] == 4:
                image = image[:, :, :3]
            else:
                if image.shape[2] != 3:
                    raise ValueError(f"Unsupported channel count: {image.shape[2]}")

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
        image, is_tiff = self._read(image_path)

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        if image.ndim == 3:
            if image.shape[2] == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_RGB2GRAY if is_tiff else cv2.COLOR_BGR2GRAY
                )
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY if is_tiff else cv2.COLOR_BGRA2GRAY)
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
