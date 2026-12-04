import json
import numpy as np


class FilterPipeline:

    def __init__(self, filters):
        self.filters = list(filters)
        names = [image_filter.name for image_filter in self.filters]
        if len(names) != len(set(names)):
            raise ValueError("Filter names must be unique within a pipeline")

    def process(self, image):
        if not self.filters:
            raise ValueError("No micro filters were selected")
        return {
            image_filter.name: image_filter(image)
            for image_filter in self.filters
        }

    def stack(self, image):
        results = self.process(image)
        return np.concatenate(list(results.values()), axis=-1)

    def process_and_store(
        self, image, source_path, store, metadata=None,
        use_cache=True, save_visualizations=False, save_montage=False,
    ):
        filter_signature = [
            {
                "name": image_filter.name,
                "parameters": vars(image_filter),
            }
            for image_filter in self.filters
        ]
        if use_cache and store.exists(source_path):
            _original, cached_features, cached_metadata = store.load(source_path)
            cached_signature = cached_metadata.get("filter_signature")
            requested_names = [f.name for f in self.filters]
            if (
                cached_signature == json.loads(
                    json.dumps(filter_signature, sort_keys=True, default=str)
                )
                and all(name in cached_features for name in requested_names)
            ):
                features = {
                    name: cached_features[name] for name in requested_names
                }
            else:
                features = self.process(image)
                save_metadata = dict(metadata or {})
                save_metadata["filter_signature"] = filter_signature
                store.save(source_path, image, features, save_metadata, storage_dtypes={f.name: getattr(f, "storage_dtype", "float32") for f in self.filters})
        else:
            features = self.process(image)
            save_metadata = dict(metadata or {})
            save_metadata["filter_signature"] = filter_signature
            store.save(source_path, image, features, save_metadata, storage_dtypes={f.name: getattr(f, "storage_dtype", "float32") for f in self.filters})

        if save_visualizations:
            store.save_visualizations(source_path, image, features)
        if save_montage:
            store.save_montage(source_path, image, features)
        return features
