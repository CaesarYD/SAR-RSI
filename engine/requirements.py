"""Exploration and completion requirements for AutoResearch runs."""

# Retained only to interpret and complete legacy runs created under the former
# fifty-fingerprint protocol.
MIN_UNIQUE_STRATEGIES = 50
TARGET_MECHANISM_HYPOTHESES = 12
EARLY_STOP_MIN_MECHANISM_HYPOTHESES = 8
BASELINE_ROUND_IDX = 0
FIRST_STRATEGY_ROUND_IDX = 1
MINIMUM_FINAL_ROUND_IDX = MIN_UNIQUE_STRATEGIES

# Control-plane exploration safeguards. Accuracy metrics in this project are
# stored as percentage points (for example, 90.25 rather than 0.9025).
MEANINGFUL_GAIN_PP = 0.2
PLATEAU_TRIGGER_ROUNDS = 5
FAMILY_WINDOW_ROUNDS = 5
FAMILY_MAX_IN_WINDOW = 3
FAMILY_COOLDOWN_ROUNDS = 3


def unique_fingerprints(values):
    return sorted({str(value) for value in values if value})


def build_strategy_progress(values):
    fingerprints = unique_fingerprints(values)
    completed = len(fingerprints)
    remaining = max(0, MIN_UNIQUE_STRATEGIES - completed)
    return {
        "minimum_required": MIN_UNIQUE_STRATEGIES,
        "evaluated_unique": completed,
        "remaining": remaining,
        "minimum_met": remaining == 0,
        "fingerprints": fingerprints,
        "baseline_counts_toward_minimum": False,
        "minimum_final_round_idx": MINIMUM_FINAL_ROUND_IDX,
    }


def build_control_progress(proposed, evaluated):
    progress = build_strategy_progress(evaluated)
    proposed_fingerprints = unique_fingerprints(proposed)
    progress.update({
        "proposed_unique": len(proposed_fingerprints),
        "proposed_fingerprints": proposed_fingerprints,
    })
    return progress


def build_hypothesis_progress(
        proposed, evaluated, target=TARGET_MECHANISM_HYPOTHESES,
        early_stop_minimum=EARLY_STOP_MIN_MECHANISM_HYPOTHESES):
    target = int(target)
    early_stop_minimum = int(early_stop_minimum)
    if target < 1 or early_stop_minimum < 1 or early_stop_minimum > target:
        raise ValueError("Research hypothesis targets must satisfy 1 <= early <= target")
    proposed_ids = unique_fingerprints(proposed)
    evaluated_ids = unique_fingerprints(evaluated)
    completed = len(evaluated_ids)
    return {
        "target": target,
        "early_stop_minimum": early_stop_minimum,
        "proposed_unique": len(proposed_ids),
        "evaluated_unique": completed,
        "remaining_to_target": max(0, target - completed),
        "target_met": completed >= target,
        "proposed_ids": proposed_ids,
        "evaluated_ids": evaluated_ids,
    }
