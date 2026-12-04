from abc import ABC, abstractmethod

import numpy as np


class BaseSeriesFilter(ABC):
    """Base interface for filters operating on a complete macro acquisition series.

    Unlike ``BaseFilter`` (one HxW or HxWx3 image), this interface receives
    a MacroSeries containing multiple images and their acquisition metadata.
    """

    name: str

    @abstractmethod
    def apply(self, series) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def __call__(self, series) -> dict[str, np.ndarray]:
        result = self.apply(series)
        if not isinstance(result, dict) or not result:
            raise TypeError(
                f"{self.name} must return a non-empty dict of feature arrays"
            )

        checked = {}
        for name, array in result.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Feature names must be non-empty strings")
            value = np.asarray(array)
            if value.dtype.hasobject or value.dtype.kind not in "biuf":
                raise TypeError(
                    f"{self.name}.{name} must be a numeric array"
                )
            if value.size == 0 or not np.isfinite(value).all():
                raise ValueError(
                    f"{self.name}.{name} contains empty or invalid values"
                )
            checked[f"{self.name}_{name}"] = value.astype(np.float32)
        return checked
