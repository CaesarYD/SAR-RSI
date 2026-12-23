"""One canonical artifact layout for new runs, with legacy compatibility."""

from pathlib import Path


def experiment_directory(root: str | Path, round_idx: int, layout: str = "legacy") -> Path:
    root = Path(root)
    if layout == "v2":
        return root / "experiments" / f"EXP-{int(round_idx):03d}"
    return root / f"round_{int(round_idx):03d}"


def experiment_directory_from_args(args, round_idx: int) -> Path:
    root = getattr(args, "research_artifact_dir", "research_artifacts")
    layout = getattr(args, "artifact_layout", "legacy")
    return experiment_directory(root, round_idx, layout)
