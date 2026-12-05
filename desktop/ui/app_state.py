from dataclasses import dataclass, field


@dataclass
class AppState:
    dataset: object | None = None
    selected_records: list = field(default_factory=list)
