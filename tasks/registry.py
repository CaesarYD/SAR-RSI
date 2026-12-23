"""Task boundary for AutoResearch engines.

Tasks own data format, model construction, loss and metric semantics.  The
research controller only consumes a scalar primary score plus named metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol
from engine.metrics import MetricReport


@dataclass
class TrainingRequest:
    config: dict
    parameters: dict
    directory: str
    seed: int = 0
    epochs: int = 1
    initial_checkpoint: str | None = None
    teacher_checkpoint: str | None = None
    adapter: Any = None
    distillation: dict = field(default_factory=dict)


@dataclass
class TrainingResult:
    metric: MetricReport
    checkpoint: str
    parameters: dict
    details: dict = field(default_factory=dict)


class TaskPlugin(Protocol):
    id: str

    def validate_config(self, config: dict) -> None: ...
    def build_data(self, args): ...
    def build_model(self, args): ...
    def load_pretrained(self, model, args): ...
    def evaluate(self, model, loader, args) -> MetricReport: ...
    def smoke_test(self, args) -> None: ...
    def supports_distillation(self, champion: dict | None = None,
                             challenger: dict | None = None) -> bool: ...
    def strategy_schema(self) -> dict: ...
    def distillation_adapters(self) -> dict: ...
    def train(self, request: TrainingRequest) -> TrainingResult: ...
    def restore(self, checkpoint: str, args=None): ...
    def preflight(self, protocol: dict) -> dict[str, bool]: ...
    def output_signature(self, config: dict) -> dict: ...
    def validation_loader(self, config: dict): ...


TASK_PLUGINS: dict[str, TaskPlugin] = {}


def register_task(plugin: TaskPlugin) -> TaskPlugin:
    name = str(plugin.id).strip()
    if not name:
        raise ValueError("Task plugin requires a non-empty id")
    existing = TASK_PLUGINS.get(name)
    if existing is not None and existing is not plugin:
        raise ValueError(f"Task plugin {name!r} is already registered")
    TASK_PLUGINS[name] = plugin
    return plugin


def get_task(name: str) -> TaskPlugin:
    if name not in TASK_PLUGINS:
        # Only load the requested task; control-plane imports stay lightweight.
        from importlib import import_module
        module = BUILTIN_TASKS.get(name)
        if module:
            import_module(module)
    try:
        return TASK_PLUGINS[name]
    except KeyError as exc:
        available = ", ".join(sorted(TASK_PLUGINS)) or "none"
        raise ValueError(f"Unknown task plugin {name!r}; available: {available}") from exc


BUILTIN_TASKS = {
    "image_classification": "tasks.classification.plugin",
    "object_detection": "tasks.detection.plugin",
    "regression": "tasks.regression.plugin",
}


def discover_task_plugins() -> None:
    # Imports deliberately happen here so old classification execution remains
    # cheap and third-party task plugins can be imported by their own loader.
    import tasks.classification.plugin  # noqa: F401
    import tasks.detection.plugin  # noqa: F401
    import tasks.regression.plugin  # noqa: F401


def task_contract(task_id):
    """Executable schemas and adapter implementations form the frozen protocol."""
    from tasks.distillation import implementation_identity
    task = get_task(task_id)
    from pathlib import Path
    import hashlib
    root = Path(__file__).resolve().parents[1]
    shared = ("engine/metrics.py", "engine/task_runtime.py", "tasks/registry.py",
              "tasks/strategy_schema.py")
    return {
        "task": task_id,
        "implementation": implementation_identity(type(task)),
        "runtime": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in shared},
        "strategy_schema": task.strategy_schema(),
        "distillation_adapters": {
            name: adapter.identity() for name, adapter in task.distillation_adapters().items()},
    }
