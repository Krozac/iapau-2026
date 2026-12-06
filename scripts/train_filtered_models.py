import argparse
from datetime import datetime, timezone
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from codecarbon import EmissionsTracker


LEVELS = {"classe": "classe", "ordre": "ordre", "famille": "famille"}
PATCH_WIDTH = 256
PATCH_HEIGHT = 256
PATCH_COUNT = 24
RANDOM_SEED = 42
FILTER_PARAMETERS = {
    "gabor": {"frequencies", "orientations", "color_mode", "storage_dtype"},
    "lbp": {"points", "radius", "method", "storage_dtype"},
    "laws": {"window_size", "remove_mean", "storage_dtype"},
    "structure_tensor": {"sigma", "storage_dtype"},
}


def _inference_parameters(filter_name: str, params: dict) -> dict:
    """Keep constructor settings and storage metadata; omit derived filter state."""
    allowed = FILTER_PARAMETERS[filter_name]
    return {key: value for key, value in params.items() if key in allowed}


def _patch_slices(height: int, width: int):
    if height < PATCH_HEIGHT or width < PATCH_WIDTH:
        raise ValueError(f"ROI image too small for 256 px patches: {width}x{height}")
    rng = np.random.default_rng(RANDOM_SEED)
    max_x, max_y = width - PATCH_WIDTH, height - PATCH_HEIGHT
    positions = set()
    max_positions = (max_x + 1) * (max_y + 1)
    while len(positions) < min(PATCH_COUNT, max_positions):
        positions.add((int(rng.integers(max_y + 1)), int(rng.integers(max_x + 1))))
    for y, x in sorted(positions):
        yield (slice(y, y + PATCH_HEIGHT), slice(x, x + PATCH_WIDTH))


def _decode_map(array: np.ndarray, name: str, metadata: dict) -> np.ndarray:
    encoding = metadata.get("feature_encodings", {}).get(name, {})
    values = np.asarray(array)
    if encoding.get("encoding") == "minmax_uint8":
        low = np.asarray(encoding["minimum"], dtype=np.float32)
        high = np.asarray(encoding["maximum"], dtype=np.float32)
        if values.ndim == 2:
            low, high = low.reshape(()), high.reshape(())
        return low + values.astype(np.float32) * (high - low) / 255.0
    return values.astype(np.float32)


def _features(maps: dict[str, np.ndarray], filter_name: str, params: dict) -> dict[str, float]:
    """Mirror core.identification._feature_row using one already-computed map patch."""
    out: dict[str, float] = {}
    if filter_name == "lbp":
        values = np.asarray(maps[filter_name][..., 0])
        bins = int(params.get("points", 8)) + 2
        hist, _ = np.histogram(values, bins=np.arange(bins + 1), range=(0, bins))
        for i, value in enumerate(hist.astype(np.float64) / max(1, int(hist.sum()))):
            out[f"f.clbp8_{i:02d}"] = float(value)
    elif filter_name == "gabor":
        values = maps[filter_name]
        orientations = len(params.get("orientations", (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)))
        for i in range(len(params.get("frequencies", (0.05, 0.15, 0.25)))):
            responses = values[..., i * orientations:(i + 1) * orientations]
            means = responses.mean(axis=(0, 1), dtype=np.float64)
            mean = float(means.mean())
            out[f"f.cgabor_f{i}_mean"] = mean
            out[f"f.cgabor_f{i}_cv"] = float(responses.std(dtype=np.float64) / max(abs(mean), 1e-12))
            out[f"f.cgabor_f{i}_aniso"] = float(means.max() - means.min()) / max(abs(mean), 1e-12)
    elif filter_name == "laws":
        names = ("L5", "E5", "S5", "W5", "R5")
        for i, first in enumerate(names):
            for j in range(i, len(names)):
                out[f"f.claws_{first}{names[j]}"] = float(maps[filter_name][..., i * 5 + j].mean(dtype=np.float64))
    elif filter_name == "structure_tensor":
        values = maps[filter_name]
        coherence, energy = values[..., 0], values[..., 1]
        out["f.cst1_coh_mean"] = float(coherence.mean(dtype=np.float64))
        out["f.cst1_coh_std"] = float(coherence.std(dtype=np.float64))
        out["f.cst1_coh_p90"] = float(np.percentile(coherence, 90))
        out["f.cst1_log_energy"] = float(np.log1p(np.maximum(energy, 0)).mean(dtype=np.float64))
        out["f.cst1_orient"] = float(np.hypot(values[..., 2].mean(), values[..., 3].mean()))
    else:
        raise ValueError(f"Unsupported filter: {filter_name}")
    return out


def _magnification(value, filename: str) -> str:
    value = str(value or "").strip().lower().replace(" ", "")
    match = re.search(r"\d+x\d+", value) or re.search(r"\d+\s*x\s*\d+", filename.lower())
    if not match:
        raise ValueError(f"Magnification missing for {filename}")
    return re.sub(r"\s+", "", match.group(0))


def _load_rows(dataset: Path, filter_names: list[str]):
    config = json.loads((dataset / "dataset_config.json").read_text(encoding="utf-8"))
    filter_config = config.get("filters", {})
    available = filter_config.get("micro", {}) or filter_config
    missing_filters = [name for name in filter_names if name not in available]
    if missing_filters:
        raise ValueError(f"Filters {missing_filters} are not present in {dataset / 'dataset_config.json'}")
    params_by_filter = {name: available[name] for name in filter_names}
    manifest = pd.read_csv(dataset / "manifest.csv", dtype=str).fillna("")
    manifest = manifest[manifest["modality"].str.lower() == "micro"].copy()
    if manifest.empty:
        raise ValueError("Manifest contains no micro images")

    rows = []
    root = dataset.resolve()
    for record in manifest.to_dict("records"):
        archive = (root / record["archive"]).resolve()
        if root not in archive.parents:
            raise ValueError(f"Unsafe archive path in manifest: {record['archive']}")
        with np.load(archive, allow_pickle=False) as npz:
            missing_arrays = [name for name in filter_names if name not in npz]
            if "original" not in npz or missing_arrays:
                raise ValueError(f"{archive} is missing original or filter arrays: {missing_arrays}")
            image = npz["original"]
            raw_meta = npz["metadata_json"] if "metadata_json" in npz else np.asarray("{}")
            metadata = json.loads(str(raw_meta.item()))
            patches = list(_patch_slices(*image.shape[:2]))
            maps = {name: _decode_map(npz[name], name, metadata) for name in filter_names}
            for name, feature_map in maps.items():
                if image.shape[:2] != feature_map.shape[:2]:
                    raise ValueError(f"Image and {name} map shapes differ in {archive}")
            patch_rows = []
            for y, x in patches:
                features = {}
                for name in filter_names:
                    features.update(_features({name: maps[name][y, x]}, name, params_by_filter[name]))
                patch_rows.append(features)
            names = patch_rows[0].keys()
            features = {key: float(np.mean([row[key] for row in patch_rows])) for key in names}
        if not record.get("individual_id"):
            raise ValueError(f"individual_id missing in manifest row: {record['archive']}")
        rows.append({**record, "magnification": _magnification(record.get("magnification"), record["filename"]), **features})
    return pd.DataFrame(rows), config, params_by_filter


def train(dataset: Path, filter_names: list[str], output: Path):
    output.mkdir(parents=True, exist_ok=True)
    model_name = filter_names[0] if len(filter_names) == 1 else "combined"
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    emissions_file = f"codecarbon_{run_stamp}.csv"
    tracker = EmissionsTracker(
        project_name=f"nacre-{model_name}",
        output_dir=str(output.resolve()),
        output_file=emissions_file,
        log_level="error",
        save_to_file=True,
    )
    tracker.start()
    try:
        rows, dataset_config, params_by_filter = _load_rows(dataset, filter_names)
        feature_columns = sorted(column for column in rows.columns if column.startswith("f."))
        summaries = {}
        for bundle_level, label_column in LEVELS.items():
            usable = rows[rows[label_column].astype(str).str.strip().ne("")].copy()

            grouped = usable.groupby(["individual_id", "magnification"], sort=True)
            samples = grouped[feature_columns].mean().reset_index()
            labels = grouped[label_column].first().reset_index(name="label")
            samples = samples.merge(labels, on=["individual_id", "magnification"])
            bundle_models = {}
            for magnification, subset in samples.groupby("magnification", sort=True):
                if subset["label"].nunique() < 2:
                    continue
                estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED))
                estimator.fit(subset[feature_columns].to_numpy(dtype=np.float32), subset["label"].astype(str))
                bundle_models[str(magnification)] = estimator
            if not bundle_models:
                raise ValueError(f"Not enough distinct {label_column} labels to train a classifier")
            bundle = {
                "format": "nacre-modele-1", "filtre": "+".join(filter_names), "niveau": bundle_level,
                "familles": list(filter_names), "colonnes": feature_columns, "modeles": bundle_models,
            }
            joblib.dump(bundle, output / f"{model_name}_{bundle_level}.joblib", compress=3)
            summaries[bundle_level] = {
                mag: {"feature_count": int(model[-1].n_features_in_),
                      "classes": [str(label) for label in model[-1].classes_]}
                for mag, model in bundle_models.items()
            }

        inference = {
            "format": "nacre-model-inference-config", "format_version": "1.0", "model": model_name,
            "filters": [{"name": name, "parameters": _inference_parameters(name, params_by_filter[name])}
                        for name in filter_names],
            "filter_parameters_from": "source dataset_config.json",
            "filter_maps_before_patching": True,
            "image_input": {"modality": "micro", "multiple_images_per_individual": True,
                             "roi_crop": dataset_config.get("micro_preprocessing", {}).get("roi_crop", {"enabled": False})},
            "patch_extraction": {"enabled": True, "patch_width": PATCH_WIDTH, "patch_height": PATCH_HEIGHT,
                                 "patch_count": PATCH_COUNT, "selection": "random_without_replacement",
                                 "random_seed": RANDOM_SEED, "aggregate": "mean_per_image_then_vote_across_images"},
            "prediction": {"taxonomy_levels": list(LEVELS), "confidence_threshold": 0.6,
                           "group_images_as_one_individual": True},
            "software": {"protocol_version": 1}, "model_files_prefix": model_name,
        }
        inference_path = output / "inference_config.json"
        inference_path.write_text(json.dumps(inference, ensure_ascii=False, indent=2), encoding="utf-8")
        (output / "dataset_config.json").write_text(json.dumps({
            "format": "nacre-trained-model-dataset", "source_dataset": str(dataset.resolve()),
            "source_dataset_id": dataset_config.get("dataset_id"), "filters": filter_names,
            "training_images": len(rows), "training_individuals": int(rows["individual_id"].nunique()),
            "patches_per_image": PATCH_COUNT, "patch_size": [PATCH_WIDTH, PATCH_HEIGHT],
            "classifiers_by_level_and_magnification": summaries,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        emissions_kg = tracker.stop()

    recap = {
        "format": "nacre-training-recap", "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(dataset.resolve()), "source_dataset_id": dataset_config.get("dataset_id"),
        "training_images": len(rows), "training_individuals": int(rows["individual_id"].nunique()),
        "filters": [{"name": name, "parameters": _inference_parameters(name, params_by_filter[name])}
                    for name in filter_names],
        "patches_per_image": PATCH_COUNT, "patch_size_px": [PATCH_WIDTH, PATCH_HEIGHT],
        "models": [f"{model_name}_{level}.joblib" for level in LEVELS],
        "inference_config": inference_path.name,
        "classifiers_by_level_and_magnification": summaries,
        "codecarbon": {"emissions_kg_co2eq": emissions_kg, "csv_file": emissions_file},
    }
    (output / "training_recap.json").write_text(
        json.dumps(recap, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"Saved models, inference config, recap and emissions report to {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("nacre_training_dataset"), help="Exported NACRE dataset folder")
    parser.add_argument("--filters", nargs="+", choices=("gabor", "lbp", "laws", "structure_tensor"), default=None,
                        help="Cached micro filters to combine; defaults to every filter in the dataset")
    parser.add_argument("--filter", choices=("gabor", "lbp", "laws", "structure_tensor"), default=None,
                        help="Train with one filter only (legacy alias for --filters)")
    parser.add_argument("--out", type=Path, default=Path("models/combined"), help="Output model folder")
    args = parser.parse_args()
    config = json.loads((args.data / "dataset_config.json").read_text(encoding="utf-8"))
    filter_config = config.get("filters", {})
    available = list(filter_config.get("micro", {}) or filter_config)
    if args.filter and args.filters:
        parser.error("Use either --filter or --filters")
    selected = args.filters or ([args.filter] if args.filter else available)
    if not selected:
        parser.error("Dataset contains no exported micro filters")
    train(args.data, selected, args.out)


if __name__ == "__main__":
    main()
