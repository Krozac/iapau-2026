from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np

from .filters.gabor import GaborFilter
from .filters.lbp import LBPFilter
from .filters.laws import LawsTextureFilter
from .filters.structure_tensor import StructureTensorFilter
from .preprocessing.loader import ImageLoader
from .preprocessing.roi import crop_micro_roi


FILTER_CLASSES = {
    "gabor": GaborFilter,
    "lbp": LBPFilter,
    "structure_tensor": StructureTensorFilter,
    "laws": LawsTextureFilter,
}


def _constructor_parameters(filter_name: str, params: dict) -> dict:
    accepted = set(inspect.signature(FILTER_CLASSES[filter_name].__init__).parameters)
    accepted.discard("self")
    return {key: value for key, value in params.items() if key in accepted}


def _magnification(path: Path) -> str:
    match = re.search(r"(\d+\s*x\s*\d+)", path.stem.lower())
    if not match:
        raise ValueError(f"Grossissement introuvable dans le nom : {path.name}")
    return re.sub(r"\s+", "", match.group(1))


def _summarize_map(maps: np.ndarray, filter_name: str, params: dict) -> dict[str, float]:
    row: dict[str, float] = {}

    if filter_name == "lbp":
        values = np.asarray(maps[..., 0])
        bins = int(params.get("points", 8)) + 2
        hist, _ = np.histogram(values, bins=np.arange(bins + 1), range=(0, bins))
        normalized_hist = hist.astype(np.float64) / max(1.0, float(hist.sum()))
        for index, value in enumerate(normalized_hist):
            row[f"f.clbp8_{index:02d}"] = float(value)
    elif filter_name == "gabor":
        orientations = len(params.get("orientations", (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)))
        for frequency_index in range(len(params.get("frequencies", (0.05, 0.15, 0.25)))):
            responses = maps[..., frequency_index * orientations:(frequency_index + 1) * orientations]
            orientation_means = responses.mean(axis=(0, 1), dtype=np.float64)
            mean = float(orientation_means.mean())
            row[f"f.cgabor_f{frequency_index}_mean"] = mean
            row[f"f.cgabor_f{frequency_index}_cv"] = float(
                responses.std(dtype=np.float64) / max(abs(mean), 1e-12)
            )
            orientation_range = float(orientation_means.max() - orientation_means.min())
            row[f"f.cgabor_f{frequency_index}_aniso"] = orientation_range / max(abs(mean), 1e-12)
    elif filter_name == "laws":
        names = ("L5", "E5", "S5", "W5", "R5")
        pair_indices = [(a, b, i * len(names) + j)
                        for i, a in enumerate(names)
                        for j, b in enumerate(names[i:], start=i)]
        for first, second, index in pair_indices:
            row[f"f.claws_{first}{second}"] = float(maps[..., index].mean(dtype=np.float64))
    else:
        coherence = maps[..., 0]
        energy = maps[..., 1]
        row["f.cst1_coh_mean"] = float(coherence.mean(dtype=np.float64))
        row["f.cst1_coh_std"] = float(coherence.std(dtype=np.float64))
        row["f.cst1_coh_p90"] = float(np.percentile(coherence, 90))
        row["f.cst1_log_energy"] = float(np.log1p(np.maximum(energy, 0)).mean(dtype=np.float64))
        row["f.cst1_orient"] = float(np.hypot(maps[..., 2].mean(), maps[..., 3].mean()))
    return row


def _feature_row(image: np.ndarray, filter_name: str, params: dict) -> dict[str, float]:
    image_filter = FILTER_CLASSES[filter_name](**_constructor_parameters(filter_name, params))
    return _summarize_map(image_filter(image), filter_name, params)


def _patch_slices(image: np.ndarray, settings: dict, seed: int):
    if not settings.get("enabled", False):
        yield (slice(None), slice(None))
        return
    width = int(settings.get("patch_width", 256))
    height = int(settings.get("patch_height", 256))
    count = int(settings.get("patch_count", 24))
    if width <= 0 or height <= 0 or count <= 0:
        raise ValueError("La taille et le nombre de patches doivent être positifs.")
    if image.shape[1] < width or image.shape[0] < height:
        raise ValueError(
            f"Image trop petite après recadrage ({image.shape[1]}×{image.shape[0]}) "
            f"pour des patches de {width}×{height}."
        )
    rng = np.random.default_rng(seed)
    max_x, max_y = image.shape[1] - width, image.shape[0] - height
    positions: set[tuple[int, int]] = set()
    max_positions = (max_x + 1) * (max_y + 1)
    while len(positions) < min(count, max_positions):
        positions.add((int(rng.integers(max_y + 1)), int(rng.integers(max_x + 1))))
    for y, x in sorted(positions):
        yield (slice(y, y + height), slice(x, x + width))


def _patches(image: np.ndarray, settings: dict, seed: int):
    for y, x in _patch_slices(image, settings, seed):
        yield image[y, x]


def image_measurements(path: str | Path, config: dict) -> tuple[str, dict[str, float]]:
    path = Path(path)
    magnification = _magnification(path)
    image = ImageLoader().load(str(path))
    roi = dict(config["image_input"]["roi_crop"])
    roi["_magnification"] = magnification
    image, _ = crop_micro_roi(image, roi)
    patch_settings = config.get("patch_extraction", {})
    configured_filters = config.get("filters")
    if configured_filters is None:
        configured_filters = [config["filter"]]
    filters = []
    for item in configured_filters:
        name, params = item["name"], item["parameters"]
        if name not in FILTER_CLASSES:
            raise ValueError(f"Filtre non pris en charge : {name}")
        image_filter = FILTER_CLASSES[name](**_constructor_parameters(name, params))
        filters.append((name, params, image_filter))
    seed = int(patch_settings.get("random_seed", 42))
    if config.get("filter_maps_before_patching", False):
        full_maps = [(name, params, image_filter(image)) for name, params, image_filter in filters]
        rows = []
        for y, x in _patch_slices(image, patch_settings, seed):
            patch_features = {}
            for name, params, feature_map in full_maps:
                patch_features.update(_summarize_map(feature_map[y, x], name, params))
            rows.append(patch_features)
    else:
        rows = []
        for patch in _patches(image, patch_settings, seed):
            patch_features = {}
            for name, params, image_filter in filters:
                patch_features.update(_summarize_map(image_filter(patch), name, params))
            rows.append(patch_features)
    names = rows[0].keys()
    return magnification, {
        name: float(np.mean([row[name] for row in rows])) for name in names
    }


def predict_individual(paths, bundles, config):

    image_rows = []
    for path in paths:
        magnification, features = image_measurements(path, config)
        image_rows.append((Path(path), magnification, features))
    level_results = {}
    details = {}
    for level, bundle in bundles.items():
        image_details = []
        for path, magnification, features in image_rows:
            model = bundle.get("modeles", {}).get(magnification)
            if model is None:
                raise ValueError(f"Aucun classifieur pour le grossissement {magnification} ({level}).")
            columns = bundle.get("colonnes", [])
            missing = [column for column in columns if column not in features]
            if missing:
                raise ValueError(f"Mesures manquantes pour {level}: {', '.join(missing)}")
            vector = np.asarray([[features[column] for column in columns]], dtype=np.float32)
            probabilities = model.predict_proba(vector)[0]
            classes = model.classes_
            image_details.append({
                "image": path.name,
                "prediction": str(classes[int(np.argmax(probabilities))]),
                "confidence": float(np.max(probabilities)),
            })
        vote_counts = {}
        for item in image_details:
            label = item["prediction"]
            vote_counts[label] = vote_counts.get(label, 0) + 1
        winner = max(vote_counts, key=vote_counts.get)
        confidence = vote_counts[winner] / len(image_details)
        level_results[level] = winner if confidence >= float(config["prediction"].get("confidence_threshold", 0.6)) else "Je ne sais pas"
        details[level] = {"confidence": confidence, "votes": image_details, "vote_counts": vote_counts}
    return level_results, details
