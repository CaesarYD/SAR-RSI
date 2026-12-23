"""Named, protocol-bound metrics; legacy records are read without rewriting."""
from dataclasses import asdict, dataclass, field
import math


@dataclass(frozen=True)
class MetricReport:
    primary_name: str
    primary_value: float
    direction: str = "maximize"
    metrics: dict[str, float] = field(default_factory=dict)
    scale: str = "raw"
    unit: str = ""
    evaluation_protocol_id: str = ""

    def __post_init__(self):
        if self.direction not in {"maximize", "minimize"}:
            raise ValueError("Metric direction must be maximize or minimize")
        if self.scale not in {"raw", "fraction", "percentage"}:
            raise ValueError("Unknown metric scale")
        if not self.primary_name or not math.isfinite(float(self.primary_value)):
            raise ValueError("A named finite primary metric is required")

    def as_dict(self):
        return asdict(self)


def metric_value(candidate):
    report = candidate.get("metric") or {}
    value = report.get("primary_value", candidate.get("accuracy"))
    if value is None or not math.isfinite(float(value)):
        raise ValueError("Candidate has no finite primary metric")
    return float(value)


def compare_candidates(candidate, incumbent, margin=0.0, direction="maximize"):
    """Positive directed gain must exceed margin; incompatible reports fail."""
    left, right = candidate.get("metric"), incumbent.get("metric")
    if left and right:
        for key in ("primary_name", "direction", "scale", "unit", "evaluation_protocol_id"):
            if left.get(key, "") != right.get(key, ""):
                raise ValueError(f"Cannot compare different metric {key}")
        direction = left["direction"]
    if direction not in {"maximize", "minimize"}:
        raise ValueError("Unknown metric direction")
    gain = metric_value(candidate) - metric_value(incumbent)
    return (gain if direction == "maximize" else -gain) > float(margin)


def report_from_args(value, args):
    evaluation = (getattr(args, "resolved_config", {}) or {}).get("evaluation", {})
    return MetricReport(
        evaluation.get("primary_metric", "top1_accuracy"), float(value),
        evaluation.get("direction", getattr(args, "metric_direction", "maximize")),
        scale=evaluation.get("scale", "percentage"), unit=evaluation.get("unit", ""),
        evaluation_protocol_id=getattr(args, "protocol_hash", ""))
