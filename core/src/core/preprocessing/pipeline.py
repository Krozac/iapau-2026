import numpy as np


class FilterPipeline:

    def __init__(self, filters):
        self.filters = filters

    def process(self, image):

        results = {}

        for image_filter in self.filters:
            results[image_filter.name] = image_filter(image)

        return results

    def stack(self, image):

        results = self.process(image)

        return np.concatenate(
            list(results.values()),
            axis=-1
        )
  
    def process_and_store(
        self,
        image,
        source_path,
        store,
        metadata=None,
        use_cache=True
    ):

        if use_cache and store.exists(source_path):

            original, features, metadata = store.load(
                source_path
            )

            print(f"[CACHE] Loaded {source_path}")

        else:

            features = self.process(image)

            store.save(
                source_path=source_path,
                original=image,
                features=features,
                metadata=metadata
            )

            print(f"[SAVED] NPZ: {source_path}")

        # Export visual representations
        store.save_visualizations(
            source_path,
            image,
            features
        )

        store.save_montage(
            source_path,
            image,
            features
        )

        return features

