from dataclasses import dataclass, field


@dataclass
class AppState:
    dataset: object | None = None
    loader_errors: list = field(default_factory=list)
    selected_records: list = field(default_factory=list)
    selected_filters: dict = field(default_factory=lambda: {
        "micro": {},
        "macro": {},
    })
    output_dir: str = ""
