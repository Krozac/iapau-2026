import json
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

import cv2


class FeatureStore:

    def __init__(
        self,
        root="data/processed",
        experiment="experiment_001"
    ):

        self.root = Path(root) / experiment
        self.root.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.root / "manifest.jsonl"

    def get_path(self, source_path):

        source_path = Path(source_path)

        output_path = self.root / source_path.with_suffix(".npz")

        return output_path

    def save(
        self,
        source_path,
        original,
        features,
        metadata=None
    ):

        output_path = self.get_path(source_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        metadata = metadata or {}

        metadata.update({
            "source": str(source_path),
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "feature_names": list(features.keys()),
            "original_shape": list(original.shape),
        })

        arrays = {
            "original": original.astype(np.float32),
            **{
                name: value.astype(np.float32)
                for name, value in features.items()
            },
            "metadata_json": np.array(
                json.dumps(metadata)
            )
        }

        temporary_path = output_path.with_name(
            output_path.name + ".tmp"
        )

        with open(temporary_path, "wb") as file:
            np.savez_compressed(file, **arrays)

        temporary_path.replace(output_path)

        self._update_manifest(
            source_path,
            output_path,
            metadata
        )

        return output_path

    def load(self, source_path):

        output_path = self.get_path(source_path)

        if not output_path.exists():
            raise FileNotFoundError(output_path)

        with np.load(
            output_path,
            allow_pickle=False
        ) as data:

            features = {
                name: data[name].copy()
                for name in data.files
                if name not in ("original", "metadata_json")
            }

            original = data["original"].copy()

            metadata = json.loads(
                str(data["metadata_json"].item())
            )

        return original, features, metadata

    def exists(self, source_path):

        return self.get_path(source_path).exists()

    def _update_manifest(
        self,
        source_path,
        output_path,
        metadata
    ):

        entry = {
            "source": str(source_path),
            "output": str(output_path),
            "feature_names": metadata["feature_names"],
            "shape": metadata["original_shape"],
            "generated_at": metadata["generated_at"]
        }

        with open(
            self.manifest_path,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(entry) + "\n"
            )


    def _normalize_for_visualization(self, image):

        image = np.asarray(image, dtype=np.float32)

        # Min-max normalization for visualization only
        min_value = np.min(image)
        max_value = np.max(image)

        if max_value - min_value < 1e-8:
            return np.zeros(image.shape, dtype=np.uint8)

        normalized = (
            (image - min_value)
            / (max_value - min_value)
            * 255
        )

        return normalized.astype(np.uint8)


    def _save_png(self, path, image):

        path.parent.mkdir(parents=True, exist_ok=True)

        image = np.asarray(image)

        if image.ndim == 3 and image.shape[2] == 3:
            # RGB -> BGR for OpenCV
            image = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

        success = cv2.imwrite(str(path), image)

        if not success:
            raise IOError(f"Could not save image: {path}")


    def save_visualizations(
        self,
        source_path,
        original,
        features
    ):

        source_path = Path(source_path)

        output_dir = (
            self.root
            / source_path.parent
            / "visualizations"
            / source_path.stem
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        # Save original RGB image
        original_png = self._normalize_for_visualization(
            original
        )

        self._save_png(
            output_dir / "original.png",
            original_png
        )

        # Save every feature channel
        for name, feature_map in features.items():

            for channel in range(feature_map.shape[-1]):

                normalized = self._normalize_for_visualization(
                    feature_map[:, :, channel]
                )

                filename = f"{name}_{channel:02d}.png"

                self._save_png(
                    output_dir / filename,
                    normalized
                )

        return output_dir


    def save_montage(
        self,
        source_path,
        original,
        features
    ):

        import matplotlib.pyplot as plt

        source_path = Path(source_path)

        output_dir = (
            self.root
            / source_path.parent
            / "visualizations"
            / source_path.stem
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        channels = [
            ("Original", original)
        ]

        for name, feature_map in features.items():

            for channel in range(feature_map.shape[-1]):

                channels.append((
                    f"{name} - {channel}",
                    feature_map[:, :, channel]
                ))

        count = len(channels)

        cols = 4
        rows = (count + cols - 1) // cols

        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(14, 3.5 * rows)
        )

        axes = np.array(axes).reshape(-1)

        for ax, (title, image) in zip(axes, channels):

            ax.imshow(
                image,
                cmap="gray" if image.ndim == 2 else None
            )

            ax.set_title(title)
            ax.axis("off")

        for ax in axes[count:]:
            ax.axis("off")

        plt.tight_layout()

        output_path = output_dir / "montage.png"

        fig.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        return output_path
