"""Core image processing package with lazy public exports."""

from importlib import import_module


_EXPORTS = {
    "process_image": (".api", "process_image"),
    "process_directory": (".api", "process_directory"),
    "DatasetExporter": (".dataset_export", "DatasetExporter"),
    "MicroImagePipeline": (".pipelines", "MicroImagePipeline"),
    "MacroSeriesPipeline": (".pipelines", "MacroSeriesPipeline"),
    "MacroSeries": (".pipelines", "MacroSeries"),
    "BaseSeriesFilter": (".pipelines", "BaseSeriesFilter"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
