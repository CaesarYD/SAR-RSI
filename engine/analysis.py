"""Render durable, evidence-backed Markdown for an AutoResearch round."""

from pathlib import Path


def _percent(value):
    return "unavailable" if value is None else f"{float(value):.2f}%"


def _is_detection(entry):
    candidate = entry.get("challenger") or {}
    return ((candidate.get("args") or {}).get("task_plugin")
            == "object_detection")


def _metric_label(entry):
    config = entry.get("baseline_configuration") or {}
    label = config.get("metric_label")
    if label:
        return label
    return "Validation mAP" if _is_detection(entry) else "Validation accuracy"


def _format_metric(value, label):
    if value is None:
        return "unavailable"
    # Detection mAP is a fraction (0.5949); classification accuracy is a
    # percentage (98.32).
    if label and "mAP" in label:
        return f"{float(value):.4f}"
    return _percent(value)


def _baseline_analysis(entry, memory_path):
    candidate = entry["challenger"]
    config = entry.get("baseline_configuration", {})
    detection = _is_detection(entry)
    per_class = "\n".join(
        f"| {idx} | {float(accuracy):.2f}% | {total} |"
        for idx, (accuracy, total) in enumerate(zip(
            candidate.get("per_class_accuracy", ()),
            candidate.get("per_class_totals", ()))))
    per_class = per_class or "| — | — | — |"
    label = _metric_label(entry)
    scope = config.get('scope_description') or (
        f"final {config.get('tail_blocks', 6)} attention blocks + fc_norm/head")
    dataset_protocol = (
        "SSDD detection protocol (fixed validation split)"
        if detection else "per-class K-shot with declared validation split")
    return f"""# Round 0 — protocol baseline

## Result

| Metric | Value |
|---|---:|
| {label} | **{_format_metric(candidate.get('accuracy'), label)}** |
| Best epoch | {candidate.get('best_epoch', 'unavailable')} |
| Model | {config.get('model', 'protocol-defined')} |
| Fine-tuning scope | {scope} |
| Dataset protocol | {dataset_protocol} |
| Batch size / epochs | {config.get('batch_size')} / {config.get('epochs')} |
| Learning rate | {config.get('lr')} |

## Per-class validation accuracy

| Class | Accuracy | Samples |
|---:|---:|---:|
{per_class}

## Interpretation

This fixed round is the protocol's control and initial champion. It is not an
agent proposal or Optuna search. Later rounds must preserve the checkpoint,
dataset, shot, seed, preprocessing, and declared validation identities.

## Artifacts

- Checkpoint: `{candidate.get('checkpoint')}`
- Research memory: `{memory_path}`
"""


def _challenge_analysis(entry, memory_path):
    before = entry.get("champion_before") or {}
    challenger = entry.get("challenger") or {}
    pair = entry.get("independent_pair") or {}
    admission = entry.get("admission") or {}
    collaboration = entry.get("collaboration") or {}
    selection = entry.get("selection") or {}
    label = _metric_label(entry)
    return f"""# Round {entry.get('round_idx')} — challenger analysis

## Independent comparison

| Candidate | Strategy | {label} |
|---|---|---:|
| Champion | `{before.get('strategy')}` | **{_format_metric(pair.get('champion_acc'), label)}** |
| Challenger | `{challenger.get('strategy')}` | **{_format_metric(pair.get('challenger_acc'), label)}** |
| Diagnostic ensemble | — | {_format_metric(pair.get('ensemble_acc'), label)} |

## Representation evidence

- Symmetric KL: {pair.get('kl_divergence', 'unavailable')}
- Jensen-Shannon: {pair.get('js_divergence', 'unavailable')}
- Linear CKA: {pair.get('feature_cka', 'unavailable')}
- Feature distance: {pair.get('feature_distance', 'unavailable')}
- Oracle gain: {pair.get('oracle_gain', 'unavailable')}

## Decision

- Admission: `{admission.get('decision', admission.get('admitted'))}`
- Distilled challenger: {_format_metric(collaboration.get('challenger_acc'), label)}
- Winner: `{selection.get('winner')}`
- Reason: {selection.get('reason', 'unavailable')}

## Artifacts

- Champion checkpoint: `{before.get('checkpoint')}`
- Challenger checkpoint: `{challenger.get('checkpoint')}`
- Research memory: `{memory_path}`
"""


def _render_round_analysis(entry, memory_path="research_memory.json"):
    candidate = entry.get("challenger") or {}
    if candidate.get("metric"):
        metric = candidate["metric"]
        before = entry.get("champion_before") or {}
        from engine.metrics import metric_value
        score = metric_value(candidate)
        previous = metric_value(before) if before else "none"
        distilled = entry.get("distilled_challenger")
        return (f"# Experiment {entry.get('round_idx')}\n\n"
                f"Primary metric: {metric['primary_name']} ({metric['direction']}, "
                f"{metric['scale']}, unit={metric.get('unit', '')})\n\n"
                f"- Champion before: {previous}\n- Independent candidate: {score}\n"
                f"- Distillation candidate: {metric_value(distilled) if distilled else 'unavailable'}\n"
                f"- Selection: {entry.get('selection', {})}\n"
                f"- Collaboration decision: {(entry.get('admission') or {}).get('decision', 'baseline')}\n"
                f"- Checkpoint: `{candidate.get('checkpoint')}`\n"
                f"- Research memory: `{memory_path}`\n")
    if entry.get("status") == "bootstrapped":
        return _baseline_analysis(entry, memory_path)
    return _challenge_analysis(entry, memory_path)


def render_round_analysis(entry, memory_path="research_memory.json"):
    return _render_round_analysis(entry, memory_path)


def write_round_analysis(entry, directory, memory_path="research_memory.json"):
    path = Path(directory) / "analysis.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_round_analysis(entry, memory_path), encoding="utf-8")
    return str(path)
