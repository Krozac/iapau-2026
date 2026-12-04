"""Efficient multi-scale, multi-orientation Gabor texture filter.

Uses cached complex Gabor kernels and FFT convolution. The complex response
combines the real and imaginary responses in one convolution per kernel.
"""
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve
from skimage.color import rgb2gray
from skimage.filters import gabor_kernel

from .base import BaseFilter


@lru_cache(maxsize=128)
def _cached_kernel(frequency, theta):
    # Cache immutable kernels across images processed with the same settings.
    kernel = gabor_kernel(float(frequency), theta=float(theta))
    kernel = np.asarray(kernel, dtype=np.complex64)
    kernel.setflags(write=False)
    return kernel


class GaborFilter(BaseFilter):
    def __init__(
        self,
        frequencies=(0.05, 0.15, 0.25),
        orientations=(0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
        color_mode="grayscale",
    ):
        super().__init__("gabor")
        self.frequencies = tuple(float(v) for v in frequencies)
        self.orientations = tuple(float(v) for v in orientations)
        self.color_mode = color_mode
        if color_mode not in ("grayscale", "channels"):
            raise ValueError("color_mode must be grayscale or channels")
        if not self.frequencies or not self.orientations:
            raise ValueError("Gabor frequencies and orientations cannot be empty")
        if any(v <= 0 or v >= 0.5 for v in self.frequencies):
            raise ValueError("Gabor frequencies must be between 0 and 0.5")

    def apply(self, image):
        if image.ndim == 2:
            channels = (image,)
        elif self.color_mode == "grayscale":
            channels = (rgb2gray(image),)
        else:
            channels = (image[..., 0], image[..., 1], image[..., 2])

        maps = []
        for channel in channels:
            # Keep working precision compact; fftconvolve supports float32/complex64.
            channel = np.ascontiguousarray(channel, dtype=np.float32)
            for frequency in self.frequencies:
                for theta in self.orientations:
                    kernel = _cached_kernel(frequency, theta)
                    pad_y = kernel.shape[0] // 2
                    pad_x = kernel.shape[1] // 2
                    padded = np.pad(
                        channel,
                        ((pad_y, pad_y), (pad_x, pad_x)),
                        mode="symmetric",
                    )
                    # Symmetric padding reproduces scipy/skimage's reflect boundary.
                    response = fftconvolve(padded, kernel, mode="valid")
                    maps.append(np.abs(response).astype(np.float32, copy=False))
        return np.stack(maps, axis=-1)
