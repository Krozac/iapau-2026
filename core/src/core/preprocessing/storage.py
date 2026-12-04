import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class FeatureStore:

    def __init__(
        self, root="data/processed", experiment="experiment_001", compress=True,
        write_manifest=True,
    ):

        self.compress = bool(compress)
        self.write_manifest = bool(write_manifest)
        self.root = Path(root) / experiment
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.jsonl"

    @staticmethod
    def _safe_relative_path(source_path):
        path = Path(source_path)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("source_path must be a safe relative path")
        return path

    def get_path(self, source_path):
        source_path = self._safe_relative_path(source_path)
        return self.root / source_path.with_suffix(".npz")

    def _write_archive(self, output_path, arrays):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_name(output_path.name + ".tmp")
        with temporary_path.open("wb") as file:
            np.savez_compressed(file, **arrays) if self.compress else np.savez(file, **arrays)
        temporary_path.replace(output_path)


    @staticmethod
    def _encode_original(original, source_bit_depth):
        original = np.asarray(original, dtype=np.float32)

        if not np.isfinite(original).all():
            raise ValueError("Original image contains non-finite values")

        if original.min() < 0 or original.max() > 1:
            raise ValueError("Original image must be normalized to [0, 1]")

        if source_bit_depth == 8:
            encoded = np.rint(original * 255).astype(np.uint8)
        elif source_bit_depth == 16:
            encoded = np.rint(original * 65535).astype(np.uint16)
        else:
            raise ValueError(
                f"Unsupported source bit depth: {source_bit_depth}"
            )

        return encoded

    @staticmethod
    def _decode_original(original, metadata):
        encoding = metadata.get("original_encoding")

        if encoding == "uint8":
            return original.astype(np.float32) / 255.0

        if encoding == "uint16":
            return original.astype(np.float32) / 65535.0

        return original.astype(np.float32)

    def _append_manifest(self, entry):
        with self.manifest_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


    @staticmethod
    def _encode_feature(value, storage_dtype):
        value = np.asarray(value)
        dtype = str(storage_dtype).lower()
        if dtype == "float32":
            return value.astype(np.float32), None
        if dtype == "float16":
            return value.astype(np.float16), None
        if dtype != "uint8":
            raise ValueError(f"Unsupported feature storage dtype: {storage_dtype}")

        # Preserve integer-coded features (such as LBP) exactly; quantize
        # continuous maps independently per final-axis channel.
        if (np.issubdtype(value.dtype, np.integer) and value.size
                and value.min() >= 0 and value.max() <= 255):
            return value.astype(np.uint8), {"encoding": "identity"}

        values = value.astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Cannot quantize non-finite feature values to uint8")
        if values.ndim == 2:
            values = values[..., np.newaxis]
        axes = tuple(range(values.ndim - 1))
        low = values.min(axis=axes)
        high = values.max(axis=axes)
        span = high - low
        safe_span = np.where(span == 0, 1, span)
        scaled = np.rint((values - low) / safe_span * 255).clip(0, 255)
        encoded = scaled.astype(np.uint8)
        if value.ndim == 2:
            encoded = encoded[..., 0]
        return encoded, {
            "encoding": "minmax_uint8",
            "minimum": low.tolist(),
            "maximum": high.tolist(),
        }

    def save(self, source_path, original, features, metadata=None, storage_dtypes=None):
        source_path = self._safe_relative_path(source_path)
        output_path = self.get_path(source_path)

        saved_metadata = dict(metadata or {})

        # The loader/pipeline must provide this information.
        source_bit_depth = int(saved_metadata.get("source_bit_depth", 8))

        encoded_original = self._encode_original(
            original, source_bit_depth
        )

        original_encoding = (
            "uint8" if source_bit_depth == 8 else "uint16"
        )

        generated_at = datetime.now(timezone.utc).isoformat()

        saved_metadata.update({
            "source": source_path.as_posix(),
            "generated_at": generated_at,
            "feature_names": list(features.keys()),
            "original_shape": list(original.shape),
            "original_encoding": original_encoding,
        })

        storage_dtypes = dict(storage_dtypes or {})
        feature_encodings = {}
        encoded_features = {}
        for name, value in features.items():
            encoded, encoding = self._encode_feature(
                value, storage_dtypes.get(name, "float32")
            )
            encoded_features[name] = encoded
            if encoding is not None:
                feature_encodings[name] = encoding
        if feature_encodings:
            saved_metadata["feature_encodings"] = feature_encodings

        arrays = {
            "original": encoded_original,
            **encoded_features,
            "metadata_json": np.asarray(
                json.dumps(saved_metadata, ensure_ascii=False, default=str)
            ),
        }

        self._write_archive(output_path, arrays)

        if self.write_manifest:
            self._append_manifest({
                "kind": "image",
                "source": source_path.as_posix(),
                "output": output_path.relative_to(self.root).as_posix(),
                "feature_names": list(features.keys()),
                "shape": list(original.shape),
                "original_encoding": original_encoding,
                "generated_at": generated_at,
            })

        return output_path

    def save_series(self, series_id, images, features, metadata=None):
        series_id = self._safe_relative_path(series_id)
        if series_id.suffix:
            raise ValueError("series_id must be a directory-like identifier")

        output_path = self.root / series_id / "features.npz"
        saved_metadata = dict(metadata or {})
        generated_at = datetime.now(timezone.utc).isoformat()
        saved_metadata.update({
            "series_id": series_id.as_posix(),
            "generated_at": generated_at,
            "feature_names": list(features.keys()),
            "image_stack_shape": list(images.shape),
        })

        arrays = {
            "image_stack": np.asarray(images, dtype=np.float32),
            **{
                name: np.asarray(value, dtype=np.float32)
                for name, value in features.items()
            },
            "metadata_json": np.asarray(
                json.dumps(saved_metadata, ensure_ascii=False, default=str)
            ),
        }
        self._write_archive(output_path, arrays)
        if self.write_manifest:
            self._append_manifest({
                "kind": "series",
                "series_id": series_id.as_posix(),
                "output": output_path.relative_to(self.root).as_posix(),
                "feature_names": list(features.keys()),
                "image_stack_shape": list(images.shape),
                "generated_at": generated_at,
            })
        return output_path

    def load(self, source_path):
        output_path = self.get_path(source_path)
        if not output_path.is_file():
            raise FileNotFoundError(output_path)
        with np.load(output_path, allow_pickle=False) as data:
            original = data["original"].copy()
            features = {
                name: data[name].copy()
                for name in data.files
                if name not in ("original", "metadata_json")
            }
            metadata = json.loads(str(data["metadata_json"].item()))
        for name, encoding in metadata.get("feature_encodings", {}).items():
            if name not in features:
                continue
            if encoding.get("encoding") == "identity":
                features[name] = features[name].astype(np.float32)
            elif encoding.get("encoding") == "minmax_uint8":
                was_2d = features[name].ndim == 2
                low = np.asarray(encoding["minimum"], dtype=np.float32)
                high = np.asarray(encoding["maximum"], dtype=np.float32)
                decoded = features[name].astype(np.float32) / 255.0
                if was_2d:
                    decoded = decoded[..., np.newaxis]
                decoded = decoded * (high - low) + low
                features[name] = decoded[..., 0] if was_2d else decoded
        return original, features, metadata

    def exists(self, source_path):
        return self.get_path(source_path).is_file()

    def save_visualizations(self, source_path, original, features):
        """Optional per-channel PNG previews; imported only when called."""
        import cv2

        source_path = self._safe_relative_path(source_path)
        output_dir = (
            self.root / source_path.parent / "visualizations" / source_path.stem
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        def normalize(array):
            array = np.asarray(array, dtype=np.float32)
            finite = np.isfinite(array)
            if not finite.any():
                return np.zeros(array.shape, dtype=np.uint8)
            low = float(array[finite].min())
            high = float(array[finite].max())
            if high - low < 1e-8:
                return np.zeros(array.shape, dtype=np.uint8)
            result = np.zeros(array.shape, dtype=np.float32)
            result[finite] = (array[finite] - low) / (high - low) * 255
            return result.astype(np.uint8)

        original_preview = normalize(original)
        if original_preview.ndim == 3 and original_preview.shape[-1] == 3:
            original_preview = cv2.cvtColor(original_preview, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(output_dir / "original.png"), original_preview):
            raise IOError(f"Could not save preview in {output_dir}")

        for name, feature_map in features.items():
            feature_map = np.asarray(feature_map)
            if feature_map.ndim == 2:
                feature_map = feature_map[..., np.newaxis]
            if feature_map.ndim != 3:
                continue
            for channel in range(feature_map.shape[-1]):
                path = output_dir / f"{name}_{channel:02d}.png"
                if not cv2.imwrite(str(path), normalize(feature_map[..., channel])):
                    raise IOError(f"Could not save preview: {path}")
        return output_dir

    def save_montage(self, source_path, original, features):
        """Optional montage PNG; matplotlib is imported only on demand."""
        import matplotlib.pyplot as plt

        source_path = self._safe_relative_path(source_path)
        output_dir = (
            self.root / source_path.parent / "visualizations" / source_path.stem
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        channels = [("Original", original)]
        for name, feature_map in features.items():
            feature_map = np.asarray(feature_map)
            if feature_map.ndim == 2:
                feature_map = feature_map[..., np.newaxis]
            if feature_map.ndim == 3:
                channels.extend(
                    (f"{name} - {index}", feature_map[..., index])
                    for index in range(feature_map.shape[-1])
                )

        cols = 4
        rows = (len(channels) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows), squeeze=False)
        flat_axes = axes.ravel()
        for ax, (title, array) in zip(flat_axes, channels):
            ax.imshow(array, cmap="gray" if np.asarray(array).ndim == 2 else None)
            ax.set_title(title)
            ax.axis("off")
        for ax in flat_axes[len(channels):]:
            ax.axis("off")
        fig.tight_layout()
        output_path = output_dir / "montage.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return output_path

    def save_series_visualizations(self, series_id, images, features):
        """Optional PNG previews for a multi-angle series and its outputs."""
        import cv2

        series_id = self._safe_relative_path(series_id)
        output_dir = self.root / series_id / "visualizations"
        output_dir.mkdir(parents=True, exist_ok=True)

        def normalize(array):
            array = np.asarray(array, dtype=np.float32)
            finite = np.isfinite(array)
            if not finite.any():
                return np.zeros(array.shape, dtype=np.uint8)
            low = float(array[finite].min())
            high = float(array[finite].max())
            if high - low < 1e-8:
                return np.zeros(array.shape, dtype=np.uint8)
            scaled = np.zeros(array.shape, dtype=np.float32)
            scaled[finite] = (array[finite] - low) / (high - low) * 255
            return scaled.astype(np.uint8)

        for index, image in enumerate(images):
            preview = normalize(image)
            if preview.ndim == 3 and preview.shape[-1] == 3:
                preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
            path = output_dir / f"input_angle_{index:02d}.png"
            if not cv2.imwrite(str(path), preview):
                raise IOError(f"Could not save preview: {path}")

        for name, value in features.items():
            value = np.asarray(value)
            if value.ndim == 2:
                value = value[..., np.newaxis]
            if value.ndim == 3:
                for channel in range(value.shape[-1]):
                    path = output_dir / f"{name}_{channel:02d}.png"
                    if not cv2.imwrite(str(path), normalize(value[..., channel])):
                        raise IOError(f"Could not save preview: {path}")
            elif value.ndim == 4:
                for frame in range(value.shape[0]):
                    for channel in range(value.shape[-1]):
                        path = output_dir / f"{name}_{frame:02d}_{channel:02d}.png"
                        if not cv2.imwrite(str(path), normalize(value[frame, ..., channel])):
                            raise IOError(f"Could not save preview: {path}")
        return output_dir
