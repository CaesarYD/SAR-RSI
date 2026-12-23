"""Metric-aware, deterministic stopping policy for AutoResearch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class StopDecision:
    stop: bool
    status: str
    reason: str
    completed_rounds: int
    gain_over_baseline: float | None
    plateau_rounds: int

    def as_dict(self):
        return {
            "stop": self.stop, "status": self.status, "reason": self.reason,
            "completed_rounds": self.completed_rounds,
            "gain_over_baseline": self.gain_over_baseline,
            "plateau_rounds": self.plateau_rounds,
        }


def directed_gain(current: float, reference: float, direction: str) -> float:
    if direction == "maximize":
        return float(current) - float(reference)
    if direction == "minimize":
        return float(reference) - float(current)
    raise ValueError(f"Unknown metric direction: {direction!r}")


def evaluate_stop_policy(
        baseline: float | None, champion: float | None,
        completed_metrics: Iterable[float], failures: int, stopping: dict,
        direction: str = "maximize", gpu_hours: float = 0.0,
        max_gpu_hours: float | None = None,
        plateau_metrics: Iterable[float] | None = None) -> StopDecision:
    metrics = [float(value) for value in completed_metrics]
    plateau_values = metrics if plateau_metrics is None else [
        float(value) for value in plateau_metrics]
    completed = len(metrics)
    minimum = int(stopping["min_completed_challenger_rounds"])
    maximum = int(stopping["max_completed_challenger_rounds"])
    target = float(stopping["target_gain_over_baseline"])
    meaningful = float(stopping["meaningful_gain"])
    patience = int(stopping["plateau_patience"])
    max_failures = int(stopping.get("max_failures", 3))
    gain = None if baseline is None or champion is None else directed_gain(
        champion, baseline, direction)

    plateau = 0
    if plateau_values:
        # A research-space expansion starts a new saturation epoch.  Target
        # gain and hard budgets still use the complete history, while plateau
        # patience is evaluated only inside the current research space.
        if plateau_metrics is None:
            anchor = float(baseline) if baseline is not None else plateau_values[0]
            values = plateau_values
        else:
            anchor = plateau_values[0]
            values = plateau_values[1:]
        for value in values:
            if directed_gain(value, anchor, direction) >= meaningful:
                anchor = value
                plateau = 0
            else:
                plateau += 1

    if completed >= minimum and gain is not None and gain >= target:
        return StopDecision(True, "success", "target gain over baseline reached",
                            completed, gain, plateau)
    if failures >= max_failures:
        return StopDecision(True, "budget_exhausted", "maximum failures reached",
                            completed, gain, plateau)
    if max_gpu_hours is not None and float(gpu_hours) >= float(max_gpu_hours):
        return StopDecision(True, "budget_exhausted", "GPU-hour budget reached",
                            completed, gain, plateau)
    if completed >= maximum:
        return StopDecision(True, "budget_exhausted", "maximum challenger rounds reached",
                            completed, gain, plateau)
    if completed >= minimum and plateau >= patience:
        return StopDecision(True, "saturated", "metric plateau reached after minimum rounds",
                            completed, gain, plateau)
    return StopDecision(False, "continue", "stopping requirements not yet met",
                        completed, gain, plateau)
