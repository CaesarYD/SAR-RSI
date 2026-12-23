import csv
import datetime
import os

import optuna


def read_results_tsv(path="results.tsv"):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)
    return rows


def get_best_result(path="results.tsv"):
    best_acc1 = 0.0
    best_row = None
    for row in read_results_tsv(path):
        try:
            acc1 = float(row.get("test_acc1", 0))
        except (ValueError, TypeError):
            acc1 = 0.0
        if acc1 > best_acc1:
            best_acc1 = acc1
            best_row = row
    return best_acc1, best_row


def log_trial_to_results_tsv(trial, method_name, args, study=None, path="results.tsv"):
    is_best = (trial.state == optuna.trial.TrialState.COMPLETE
               and study is not None
               and study.best_trial is not None
               and trial.number == study.best_trial.number)
    status = "keep" if is_best else "pruned" if trial.state == optuna.trial.TrialState.PRUNED else "discard"

    acc1 = trial.value if trial.value is not None else 0
    n_trials = len(study.trials) if study else 1
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE] if study else [trial]
    params_str = "{" + ", ".join(f"\"{k}\":{v}" for k, v in trial.params.items()) + "}"

    row = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "experiment_type": "finetune_method",
        "files_changed": method_name,
        "change_summary": f"{method_name} Optuna search ({len(completed)} completed / {n_trials} total) on {args.dataset_name}",
        "change_reason": f"Optuna best trial #{trial.number}",
        "best_params": params_str,
        "test_acc1": f"{acc1:.3f}" if acc1 else "0",
        "test_acc5": "0",
        "test_loss": "0",
        "status": status,
    }

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    file_has_header = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys(), delimiter="\t")
        if not file_has_header:
            writer.writeheader()
        writer.writerow(row)


def generate_study_report(study, sampler_name=None):
    lines = []
    lines.append(f"Study: {study.study_name}")
    lines.append(f"Direction: {study.direction.name}")
    if sampler_name is not None:
        lines.append(f"Sampler: {sampler_name}")
    lines.append(f"Total trials: {len(study.trials)}")
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    lines.append(f"Completed: {len(completed)}, Pruned: {len(pruned)}")

    if study.best_trial:
        best = study.best_trial
        lines.append(f"\nBest trial #{best.number}: acc1={best.value:.4f}")
        lines.append("Best params:")
        for k, v in best.params.items():
            lines.append(f"  {k}: {v}")

    if len(completed) >= 2:
        try:
            importance = optuna.importance.get_param_importances(study)
            lines.append("\nParameter importance:")
            for k, v in importance.items():
                lines.append(f"  {k}: {v:.4f}")
        except Exception:
            pass

    return "\n".join(lines)
