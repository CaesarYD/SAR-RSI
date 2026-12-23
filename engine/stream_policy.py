"""Explicit factorial stream policies for new revision experiments."""
from __future__ import annotations


def validate_stream_policy(spec):
    flags = spec.get("ablation") or {}
    if "implicit_stream" not in flags:
        return  # Legacy frozen protocols retain their original semantics.
    for key in ("explicit_stream", "implicit_stream"):
        if not isinstance(flags.get(key), bool):
            raise ValueError(f"ablation.{key} must be a YAML boolean")
    policy = spec["collaboration"]
    enabled = flags["implicit_stream"]
    if policy.get("mode") != ("always" if enabled else "never"):
        raise ValueError("Implicit-stream flag and collaboration.mode disagree")
    if enabled:
        if int(policy.get("training_epochs", 0)) < 1:
            raise ValueError("Enabled implicit stream requires positive distillation epochs")
        trials = int(policy.get("search_trials", 0))
        if trials < 0 or trials == 1:
            raise ValueError("KD search requires at least two trials, or zero for fixed KD")
        if trials:
            weights = policy.get("alpha_choices", [])
            temperatures = policy.get("temperature_choices", [])
            if not weights or any(not 0 < float(value) <= 1 for value in weights):
                raise ValueError("Required implicit-stream search needs positive alpha_choices")
            if not temperatures or any(float(value) <= 0 for value in temperatures):
                raise ValueError("KD search needs positive temperature_choices")
        if not 0 < float(policy.get("weight", 0)) <= 1:
            raise ValueError("Enabled implicit stream requires a positive KD weight")
        if int(policy.get("max_collaboration_rounds", 0)) < int(
                spec["stopping"]["max_completed_challenger_rounds"]):
            raise ValueError("KD budget must cover every completed challenger round")
        if policy.get("on_incompatible", "error") != "error":
            raise ValueError("Required KD must fail on incompatibility, never silently skip")
    elif (int(policy.get("training_epochs", 0)) != 0
          or int(policy.get("max_collaboration_rounds", 0)) != 0
          or int(policy.get("search_trials", 0)) != 0):
        raise ValueError("Disabled implicit stream requires zero KD epochs, trials and rounds")


def assert_required_transfer(config, admission):
    if (config.get("ablation") or {}).get("implicit_stream") is True:
        if not admission.get("admitted"):
            raise RuntimeError("Required implicit-stream distillation was not admitted: "
                               + str(admission.get("decision")))

