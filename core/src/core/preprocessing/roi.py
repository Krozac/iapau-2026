from __future__ import annotations

import numpy as np


def crop_micro_roi(image: np.ndarray, config: dict | None = None):
    """Remove fixed annotation margins from a micro image.

    Config format:
        enabled: true
        default: {top: 35, bottom: 45, left: 0, right: 150}
        by_magnification:
            "200x200": {top: 35, bottom: 45, left: 0, right: 150}

    Per-magnification values override the defaults. Margins are pixels.
    Returns (cropped_image, applied_margins).
    """
    config = dict(config or {})
    if not config.get("enabled", True):
        return image, {"top": 0, "bottom": 0, "left": 0, "right": 0}

    margins = dict(config.get("default", {}))
    magnification = str(config.get("_magnification", "")).strip()
    overrides = config.get("by_magnification", {})
    if magnification in overrides:
        margins.update(overrides[magnification])

    normalized = {}
    for side in ("top", "bottom", "left", "right"):
        value = margins.get(side, 0)
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise ValueError(f"ROI margin '{side}' must be a non-negative integer")
        normalized[side] = int(value)

    height, width = image.shape[:2]
    y0 = normalized["top"]
    y1 = height - normalized["bottom"]
    x0 = normalized["left"]
    x1 = width - normalized["right"]
    if y0 >= y1 or x0 >= x1:
        raise ValueError(
            f"ROI margins {normalized} remove the entire image of size {width}x{height}"
        )

    cropped = image[y0:y1, x0:x1].copy()
    return cropped, normalized
