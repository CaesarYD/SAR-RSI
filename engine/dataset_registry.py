"""Dataset catalogue and filesystem preflight for AutoResearch.

The catalogue is deliberately a small YAML-backed registry.  A database
adapter can implement the same ``resolve`` contract later without leaking
storage-specific logic into the research workflow.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class DatasetRegistryError(ValueError):
    pass


@dataclass(frozen=True)
class ResolvedDataset:
    dataset_id: str
    task: str
    root: Path
    metadata: dict[str, Any]


class YamlDatasetRegistry:
    """Resolve a logical dataset ID to the first available local location."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise DatasetRegistryError(f"Dataset catalogue not found: {self.path}")
        payload = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        datasets = payload.get("datasets")
        if not isinstance(datasets, Mapping):
            raise DatasetRegistryError("Dataset catalogue requires a datasets mapping")
        self.datasets = dict(datasets)

    def resolve(self, dataset_id: str, preferred_root: str | None = None) -> ResolvedDataset:
        try:
            entry = dict(self.datasets[dataset_id])
        except KeyError as exc:
            available = ", ".join(sorted(self.datasets)) or "none"
            raise DatasetRegistryError(
                f"Dataset {dataset_id!r} is not registered; available: {available}"
            ) from exc
        candidates = []
        if preferred_root:
            candidates.append(preferred_root)
        candidates.extend(entry.get("locations") or [])
        root = next((Path(str(item)).expanduser().resolve()
                     for item in candidates if Path(str(item)).expanduser().is_dir()), None)
        if root is None:
            raise DatasetRegistryError(
                f"Dataset {dataset_id!r} has no available location; checked: {candidates}")
        return ResolvedDataset(
            dataset_id=dataset_id,
            task=str(entry.get("task", "")),
            root=root,
            metadata={key: value for key, value in entry.items() if key != "locations"},
        )


def profile_dataset(dataset: ResolvedDataset) -> dict[str, Any]:
    """Return cheap, deterministic dataset facts without importing torch."""
    root = dataset.root
    if dataset.task == "image_classification":
        splits = {}
        for split_name in ("TRAIN", "TEST", "VAL"):
            split = root / split_name
            if not split.is_dir():
                continue
            classes = [item for item in split.iterdir() if item.is_dir()]
            files = [item for item in split.rglob("*") if item.is_file()]
            splits[split_name.lower()] = {
                "classes": len(classes), "samples": len(files),
                "class_names": sorted(item.name for item in classes),
            }
        return {"id": dataset.dataset_id, "root": str(root),
                "task": dataset.task, "splits": splits}

    annotations = {}
    ann_dir = root / str(dataset.metadata.get("annotation_dir", "annotations"))
    for path in sorted(ann_dir.glob("*.json")) if ann_dir.is_dir() else ():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            annotations[path.name] = {
                "images": len(payload.get("images", [])),
                "annotations": len(payload.get("annotations", [])),
                "categories": len(payload.get("categories", [])),
            }
        except (OSError, json.JSONDecodeError) as exc:
            annotations[path.name] = {"error": str(exc)}
    return {"id": dataset.dataset_id, "root": str(root),
            "task": dataset.task, "annotations": annotations}
