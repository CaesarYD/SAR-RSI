"""Persistent Optuna search for full-budget soft-distillation settings."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import shutil

import numpy as np
import optuna
import torch
from engine.artifacts import experiment_directory_from_args

from trainer.distillation_trainer import ChampionChallengerTrainer
from util.datasets_for_tune import get_research_validation_source


DEFAULT_ALPHA_CHOICES = (0.0, 0.05, 0.10, 0.15, 0.25, 0.40)
DEFAULT_TEMPERATURE_CHOICES = (1.0, 2.0, 3.0, 4.0, 6.0)


def _checkpoint_digest(path):
    """Hash checkpoint contents so a study belongs to one exact model pair."""
    if not path or not os.path.isfile(path):
        marker = f"missing:{os.path.abspath(path or '')}"
        return hashlib.sha256(marker.encode("utf-8")).hexdigest()
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _choices(values, required, minimum, maximum=None):
    numeric = {float(value) for value in values}
    numeric.update(float(value) for value in required)
    if any(value < minimum for value in numeric):
        raise ValueError(f"Search choices must be >= {minimum}: {sorted(numeric)}")
    if maximum is not None and any(value > maximum for value in numeric):
        raise ValueError(f"Search choices must be <= {maximum}: {sorted(numeric)}")
    return tuple(sorted(numeric))


def build_collaboration_study_key(champion, challenger, args, epochs):
    """Return a stable key for one checkpoint pair and validation protocol."""
    required_kd = ((getattr(args, "resolved_config", {}) or {}).get("ablation") or {}).get("implicit_stream") is True
    alpha_choices = _choices(
        getattr(args, "collab_alpha_choices", DEFAULT_ALPHA_CHOICES),
        (getattr(args, "collab_distill_weight", 0.15),) if required_kd
        else (0.0, getattr(args, "collab_distill_weight", 0.15)), 0.0, 1.0)
    if required_kd and any(value <= 0 for value in alpha_choices):
        raise ValueError("Required implicit-stream search cannot include zero KD weight")
    temperature_choices = _choices(
        getattr(args, "collab_temperature_choices", DEFAULT_TEMPERATURE_CHOICES),
        (1.0, getattr(args, "collab_temperature", 3.0)), 1e-8)
    payload = {
        "task_contract": (getattr(args, "resolved_config", {}) or {}).get("task_contract"),
        "champion_checkpoint_sha256": _checkpoint_digest(
            champion.get("checkpoint")),
        "challenger_checkpoint_sha256": _checkpoint_digest(
            challenger.get("checkpoint")),
        "challenger_fingerprint": (
            challenger.get("proposal") or {}).get("fingerprint"),
        "model": getattr(args, "model", None),
        "dataset_name": getattr(args, "dataset_name", None),
        "data_path": str(getattr(args, "data_path", "")),
        "validation_source": get_research_validation_source(args),
        "seed": getattr(args, "seed", 0),
        "epochs": int(epochs),
        "lr_scale": float(getattr(args, "collab_lr_scale", 0.1)),
        "alpha_choices": list(alpha_choices),
        "temperature_choices": list(temperature_choices),
        "loss": "convex_supervised_plus_t2_teacher_student_kl_v1",
        "selection_protocol": "single_best_search_trial_v1",
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20], payload


def _seed_from_key(base_seed, study_key, namespace, index):
    payload = f"{base_seed}:{study_key}:{namespace}:{index}".encode("utf-8")
    offset = int(hashlib.sha256(payload).hexdigest()[:8], 16)
    return (int(base_seed) + offset) % (2 ** 32)


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_once(
        args, champion, challenger, train_loader, validation_loader,
        device, epochs, alpha, temperature, seed):
    _seed_everything(seed)
    trainer = ChampionChallengerTrainer(
        args, champion, challenger,
        distill_weight=alpha,
        distill_temperature=temperature,
        device=device)
    result = trainer.train(
        train_loader, validation_loader,
        num_epochs=epochs,
        eval_every=getattr(args, "eval_every", 30))
    return trainer, result


def run_collaboration_search(
        args, champion, challenger, train_loader, validation_loader,
        device, round_idx, epochs, independent_accuracy):
    """Search alpha/T and return the best search trial without rerunning it."""
    study_key, schema = build_collaboration_study_key(
        champion, challenger, args, epochs)
    alpha_choices = tuple(schema["alpha_choices"])
    temperature_choices = tuple(schema["temperature_choices"])
    total_trials = max(2, int(getattr(args, "collab_trials", 6)))
    minimum_gain = float(getattr(
        args, "collab_min_mean_gain", 0.2))
    round_dir = str(experiment_directory_from_args(args, round_idx))
    search_checkpoint_dir = os.path.join(
        round_dir, "distillation_search")
    canonical_checkpoint = os.path.join(
        round_dir, "challenger_distilled_best.pth")
    summary_path = os.path.join(round_dir, "collaboration_search.json")
    os.makedirs(search_checkpoint_dir, exist_ok=True)
    study_name = f"collaboration_{study_key}"
    sampler_seed = _seed_from_key(
        getattr(args, "seed", 0), study_key, "sampler", 0)
    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=sampler_seed, multivariate=True),
        pruner=optuna.pruners.NopPruner(),
        storage=getattr(args, "optuna_storage", None),
        load_if_exists=True)
    stored_schema = study.user_attrs.get("collaboration_schema")
    if stored_schema and stored_schema != schema:
        raise ValueError(
            f"Collaboration study {study_name!r} has an incompatible schema")
    if not stored_schema:
        study.set_user_attr("collaboration_schema", schema)
    if not study.trials:
        study.enqueue_trial({
            "distill_weight": float(getattr(
                args, "collab_distill_weight", 0.15)),
            "temperature": float(getattr(
                args, "collab_temperature", 3.0)),
        })
        if 0.0 in alpha_choices:
            study.enqueue_trial({"distill_weight": 0.0, "temperature": 1.0})

    def objective(trial):
        alpha = trial.suggest_categorical(
            "distill_weight", list(alpha_choices))
        temperature = trial.suggest_categorical(
            "temperature", list(temperature_choices))
        seed = _seed_from_key(
            getattr(args, "seed", 0), study_key, "search", trial.number)
        trainer = None
        try:
            trainer, result = _run_once(
                args, champion, challenger, train_loader, validation_loader,
                device, epochs, alpha, temperature, seed)
            trial.set_user_attr("seed", seed)
            trial.set_user_attr("epochs_run", result["epochs_run"])
            trial.set_user_attr("ensemble_acc", result["ensemble_acc"])
            checkpoint = os.path.join(
                search_checkpoint_dir, f"trial_{trial.number:04d}.pth")
            trainer.save_challenger(checkpoint, metadata={
                "round_idx": round_idx,
                "study_name": study_name,
                "study_key": study_key,
                "search_trial": trial.number,
                "seed": seed,
                "distill_weight": alpha,
                "distill_temperature": temperature,
                "selection_protocol": "single_best_search_trial_v1",
            })
            trial.set_user_attr("checkpoint", checkpoint)
            trial.set_user_attr("metrics", result)
            return float(result["challenger_acc"])
        finally:
            if trainer is not None:
                del trainer
                _release_memory()

    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE]
    remaining = max(0, total_trials - len(completed))
    if remaining:
        study.optimize(objective, n_trials=remaining)
    completed = sorted(
        (trial for trial in study.trials
         if trial.state == optuna.trial.TrialState.COMPLETE
         and trial.value is not None),
        key=lambda trial: float(trial.value), reverse=True)
    if not completed:
        raise RuntimeError("Collaboration search produced no completed trial")

    best_trial = completed[0]
    selected_accuracy = float(best_trial.value)
    gain_over_independent = selected_accuracy - float(independent_accuracy)
    promotion_eligible = gain_over_independent >= minimum_gain
    if os.path.isfile(summary_path) and os.path.isfile(canonical_checkpoint):
        try:
            with open(summary_path, "r", encoding="utf-8") as stream:
                cached = json.load(stream)
            cache_matches = (
                cached.get("study_key") == study_key
                and cached.get("selection_protocol")
                == "single_best_search_trial_v1"
                and cached.get("total_trial_budget") == total_trials
                and cached.get("completed_trials") == len(completed)
                and cached.get("epochs_per_trial") == int(epochs)
                and cached.get("minimum_gain") == minimum_gain
                and cached.get("selected", {}).get("search_trial")
                == best_trial.number)
            selected_metrics = cached.pop("selected_trial_metrics", None)
            if cache_matches and selected_metrics:
                cached["summary_path"] = summary_path
                cached["cache_hit"] = True
                selected_cached = cached["selected"]
                collaboration = {
                    **selected_metrics,
                    "hyperparameter_search": cached,
                    "promotion_eligible": selected_cached[
                        "promotion_eligible"],
                    "validation_mean_accuracy": selected_cached[
                        "search_accuracy"],
                    "validation_std_accuracy": 0.0,
                    "mean_gain_over_independent": selected_cached[
                        "gain_over_independent"],
                }
                return collaboration, canonical_checkpoint
        except (OSError, ValueError, KeyError, TypeError):
            pass
    selected_checkpoint = best_trial.user_attrs.get("checkpoint")
    selected_metrics = best_trial.user_attrs.get("metrics")
    if not selected_checkpoint or not os.path.isfile(selected_checkpoint):
        raise RuntimeError(
            "The best collaboration trial has no saved checkpoint")
    if not isinstance(selected_metrics, dict):
        raise RuntimeError(
            "The best collaboration trial has no saved metrics")
    shutil.copy2(selected_checkpoint, canonical_checkpoint)

    summary = {
        "study_name": study_name,
        "cache_hit": False,
        "study_key": study_key,
        "sampler": "TPESampler",
        "pruner": "NopPruner",
        "total_trial_budget": total_trials,
        "completed_trials": len(completed),
        "epochs_per_trial": int(epochs),
        "selection_protocol": "single_best_search_trial_v1",
        "baseline_configuration": {
            "distill_weight": float(getattr(
                args, "collab_distill_weight", 0.15)),
            "temperature": float(getattr(
                args, "collab_temperature", 3.0)),
        },
        "control_configuration": ({"distill_weight": 0.0, "temperature": 1.0}
                                  if 0.0 in alpha_choices else None),
        "top_k": 1,
        "validation_repeats": 0,
        "shared_validation_seeds": [],
        "minimum_gain": minimum_gain,
        "trials": [{
            "search_trial": trial.number,
            "distill_weight": float(trial.params["distill_weight"]),
            "temperature": float(trial.params["temperature"]),
            "search_accuracy": float(trial.value),
            "seed": trial.user_attrs.get("seed"),
        } for trial in completed],
        "selected": {
            "search_trial": best_trial.number,
            "distill_weight": float(best_trial.params["distill_weight"]),
            "temperature": float(best_trial.params["temperature"]),
            "search_accuracy": selected_accuracy,
            "gain_over_independent": gain_over_independent,
            "promotion_eligible": promotion_eligible,
        },
    }
    file_summary = {
        **summary,
        "selected_trial_metrics": selected_metrics,
    }
    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(file_summary, stream, indent=2, ensure_ascii=False)
    summary["summary_path"] = summary_path
    for trial in completed:
        path = trial.user_attrs.get("checkpoint")
        if path and os.path.isfile(path):
            os.remove(path)

    collaboration = {
        **selected_metrics,
        "hyperparameter_search": summary,
        "promotion_eligible": promotion_eligible,
        "validation_mean_accuracy": selected_accuracy,
        "validation_std_accuracy": 0.0,
        "mean_gain_over_independent": gain_over_independent,
    }
    return collaboration, canonical_checkpoint
