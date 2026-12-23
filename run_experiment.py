"""Task-aware experiment entrypoint.

``main_tune.py`` intentionally remains the classification implementation.
This entrypoint resolves a profile, validates its task plugin, and dispatches
only to a task that supplies an executable runner.
"""

from __future__ import annotations

from engine.config import (
    ConfigError,
    apply_experiment_config,
    load_experiment_config,
    persist_resolved_config,
)
from tasks.registry import discover_task_plugins, get_task
from util import misc


def get_args_parser():
    # Transitional reuse of the classification parser retains current CLI
    # compatibility. Task-specific parsers will move into their plugins once a
    # detection data/trainer adapter is added.
    from engine.cli_args import get_args_parser as classification_parser
    return classification_parser()


def main(argv=None):
    args = get_args_parser().parse_args(argv)
    if not args.config:
        raise ConfigError("run_experiment.py requires --config <profile>")
    config = load_experiment_config(args.config, args.config_overrides)
    apply_experiment_config(args, config)
    discover_task_plugins()
    task = get_task(args.task_plugin)
    task.validate_config(config)
    if "task_contract" in config:
        from tasks.registry import task_contract
        if config["task_contract"] != task_contract(task.id):
            raise ConfigError("Task/adapter implementation changed after protocol freeze")
    # Initialize distributed mode for the detection task only; classification
    # initializes inside main_manual() and its CC path is single-process.
    if task.id == "object_detection":
        misc.init_distributed_mode(args)
    persist_resolved_config(args)
    if task.id == "image_classification":
        from main_tune import main as run_classification
        return run_classification(args, config_loaded=True)
    runner = getattr(task, "run", None)
    if runner is None:
        raise NotImplementedError(
            f"Task {task.id!r} has no executable runner. Implement its data, "
            "trainer, evaluator and smoke test before launching research.")
    return runner(args)


if __name__ == "__main__":
    main()
