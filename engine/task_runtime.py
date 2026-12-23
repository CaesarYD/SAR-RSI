"""One-round task-independent runner using TaskPlugin training contracts."""
import copy
import hashlib
import json
import os
from pathlib import Path

import optuna
import yaml

from engine.artifacts import experiment_directory_from_args
from engine.memory import ResearchMemory
from engine.metrics import compare_candidates, metric_value
from engine.proposer import load_composite_manifest
from tasks.distillation import CompatibilityReport, decide_distillation
from tasks.registry import TrainingRequest, task_contract


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _checkpoint_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _suggest(trial, name, distribution):
    if isinstance(distribution, optuna.distributions.CategoricalDistribution):
        return trial.suggest_categorical(name, distribution.choices)
    if isinstance(distribution, optuna.distributions.IntDistribution):
        return trial.suggest_int(name, distribution.low, distribution.high,
                                 step=distribution.step, log=distribution.log)
    if isinstance(distribution, optuna.distributions.FloatDistribution):
        return trial.suggest_float(name, distribution.low, distribution.high,
                                   step=distribution.step, log=distribution.log)
    raise ValueError(f"Unsupported distribution: {distribution}")


def _candidate(task, result, proposal, source, config):
    if not Path(result.checkpoint).is_file():
        raise ValueError("Training did not produce a reusable checkpoint")
    metric = result.metric
    evaluation = config["evaluation"]
    if (metric.primary_name != evaluation["primary_metric"]
            or metric.direction != evaluation["direction"]
            or metric.scale != evaluation.get("scale", "raw")
            or metric.unit != evaluation.get("unit", "")
            or metric.evaluation_protocol_id != config["protocol_hash"]):
        raise ValueError("Task result violates the frozen metric protocol")
    return {"strategy": proposal.get("research", {}).get("strategy_family", "fixed_baseline"),
            "method": result.parameters.get("model", task.id), "params": result.parameters,
            "metric": metric.as_dict(), "checkpoint": result.checkpoint,
            "proposal": proposal, "source": source, "details": result.details,
            "output_signature": task.output_signature(config)}


def _search(task, config, parameters, directory, distributions, budget, identity,
            seed, epochs, proposal, initial=None, teacher=None, adapter=None, kd=None):
    """One persistent study, with the same metric direction at every stage."""
    directory.mkdir(parents=True, exist_ok=True)
    # Consume once so a later distillation study in this worker is not forced
    # to reuse the independent control/treatment parameters.
    controlled = os.environ.pop("AUTORESEARCH_ENQUEUED_TRIALS", None)
    context = {"identity": identity, "parameters": parameters, "epochs": epochs,
                 "distributions": {k: optuna.distributions.distribution_to_json(v)
                                   for k, v in distributions.items()},
                 "seed": seed, "contract": task_contract(task.id),
                 "protocol": config["protocol_hash"],
                 "controlled_trials": json.loads(controlled) if controlled else None}
    key = _hash(context)
    study = optuna.create_study(
        study_name=directory.name + "_" + key[:20],
        storage=f"sqlite:///{directory / 'study.db'}", load_if_exists=True,
        direction=config["evaluation"]["direction"],
        sampler=optuna.samplers.TPESampler(seed=seed), pruner=optuna.pruners.NopPruner())
    if study.user_attrs.get("identity", key) != key:
        raise ValueError("Study identity changed")
    study.set_user_attr("identity", key)
    if controlled and not study.trials:
        trials = json.loads(controlled)
        if not isinstance(trials, list) or len(trials) != 2:
            raise ValueError("Controlled contrast requires exactly two enqueued trials")
        for params in trials:
            if not isinstance(params, dict) or set(params) != set(distributions):
                raise ValueError(
                    "Each controlled trial must pin the complete Optuna search space")
            study.enqueue_trial(params)
    if teacher and not study.trials and "weight" in distributions:
        choices = distributions["weight"].choices
        positive = next((v for v in choices if float(v) > 0), 0.0)
        study.enqueue_trial({"weight": 0.0})
        if positive:
            study.enqueue_trial({"weight": positive})

    def objective(trial):
        sampled = {name: _suggest(trial, name, distribution) for name, distribution in distributions.items()}
        training_params = dict(parameters) if teacher else {**parameters, **sampled}
        distillation = {**(kd or {}), **sampled} if teacher else {}
        result = task.train(TrainingRequest(
            config=config, parameters=training_params,
            directory=str(directory / f"trial_{trial.number:04d}"),
            seed=seed, epochs=epochs, initial_checkpoint=initial,
            teacher_checkpoint=teacher, adapter=adapter, distillation=distillation))
        source = ("distillation" if float(distillation.get("weight", 0)) > 0
                  else "supervised_continuation") if teacher else "independent"
        candidate = _candidate(task, result, proposal, source, config)
        candidate["distillation"] = distillation if teacher else None
        trial.set_user_attr("candidate", candidate)
        return result.metric.primary_value

    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if controlled:
        budget = max(2, budget)
    remaining = max(0, budget - completed)
    if remaining:
        study.optimize(objective, n_trials=remaining)
    best = study.best_trial.user_attrs["candidate"]
    if not Path(best["checkpoint"]).is_file():
        raise ValueError("Best trial checkpoint is missing; cannot silently rerun completed evidence")
    summary = {"identity": key, "context": context, "direction": study.direction.name.lower(),
               "selected_trial": study.best_trial.number,
               "trials": [{"number": t.number, "value": t.value, "parameters": t.params,
                           "state": t.state.name} for t in study.trials]}
    (directory / "search.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return copy.deepcopy(best), summary


def run_task_round(task, args):
    config = args.resolved_config
    task.validate_config(config)
    contract = task_contract(task.id)
    if config.get("task_contract", contract) != contract:
        raise ValueError("Task or distillation implementation changed; use a new protocol root")
    memory = ResearchMemory(args.research_memory_file)
    memory.configure_protocol(getattr(args, "research_policy", {}), config["protocol_hash"])
    round_idx = memory.get_next_round_idx()
    directory = Path(experiment_directory_from_args(args, round_idx))
    directory.mkdir(parents=True, exist_ok=True)
    before = memory.get_champion()
    seed = int(config.get("runtime", {}).get("seed", 0))
    baseline = {k: v for k, v in config["baseline"].items()
                if k not in {"id", "mode", "finetune_candidates"}}
    proposal = {}
    try:
        if round_idx == 0:
            if before is not None:
                raise ValueError("Baseline cannot run with an existing champion")
            result = task.train(TrainingRequest(
                config=config, parameters=baseline, directory=str(directory / "baseline"),
                seed=seed, epochs=int(baseline["epochs"]),
                initial_checkpoint=baseline.get("finetune")))
            candidate = _candidate(task, result, {"fingerprint": _hash(baseline)}, "fixed_baseline", config)
            winner = candidate
            entry = {"round_idx": 0, "status": "bootstrapped", "challenger": candidate,
                     "champion_before": None, "collaboration": None,
                     "baseline_configuration": {"optuna": False, "manifest_consumed": False},
                     "selection": {"winner": "baseline", "reason": "fixed baseline initializes champion"}}
        else:
            if before is None:
                raise ValueError("A completed baseline is required")
            spec = load_composite_manifest(args.strategy_manifest)
            if spec.task_metadata != {"plugin": task.id}:
                raise ValueError("Challenger task does not match protocol")
            from engine.workflow import AutoResearchWorkflow
            AutoResearchWorkflow._assert_new_strategy(spec, memory)
            if spec.fingerprint in memory.evaluated_fingerprints():
                raise ValueError("Fingerprint already evaluated")
            proposal = {"fingerprint": spec.fingerprint, "research": spec.research_metadata,
                        "mechanism_key": spec.mechanism_key, "task": spec.task_metadata,
                        "components": spec.components, "implementation_ids": spec.implementation_ids,
                        "search_space_schema": spec.search_space_schema}
            parameters = {**baseline, **config.get("training", {}), **spec.args}
            for space, name in task.strategy_schema().get("component_parameters", {}).items():
                parameters[name] = spec.components[space]
            parameters.pop("finetune", None)
            epochs = int(parameters["epochs"])
            budget = max(1, int(config.get("research", {}).get("challenger_trials", 1)))
            candidate, search = _search(
                task, config, parameters, directory / "independent", spec.search_space,
                budget if spec.search_space else 1, spec.study_key, seed, epochs, proposal,
                initial=baseline.get("finetune"))
            policy = config.get("collaboration", {"mode": "never"})
            adapters = task.distillation_adapters()
            adapter_id = policy.get("adapter", next(iter(adapters), None))
            adapter = adapters.get(adapter_id)
            compatibility = (adapter.check_pair(before["output_signature"], candidate["output_signature"], config)
                             if adapter else CompatibilityReport(False, str(adapter_id), ("adapter_unavailable",)))
            evidence = {"available": False, "reason": "not_measured"}
            if compatibility.supported and policy.get("mode") == "auto":
                teacher_model, student_model = task.restore(before["checkpoint"]), task.restore(candidate["checkpoint"])
                teacher_model.eval().requires_grad_(False)
                student_model.eval()
                evidence = adapter.measure_transfer_evidence(
                    teacher_model, student_model, task.validation_loader(config))
            admission = decide_distillation(
                compatibility, policy, spec.research_metadata["collaboration_recommendation"], evidence,
                sum(item.get("collaboration") is not None for item in memory.get_all_rounds()))
            from engine.stream_policy import assert_required_transfer
            assert_required_transfer(config, admission)
            admission["adapter"] = adapter.identity() if adapter else None
            collab_dir = directory / "collaboration"
            collab_dir.mkdir(exist_ok=True)
            (collab_dir / "decision.yaml").write_text(yaml.safe_dump(admission, sort_keys=False), encoding="utf-8")
            distilled, collaboration = None, None
            if admission["admitted"]:
                search_trials = int(policy.get("search_trials", 0))
                if search_trials < 0 or search_trials == 1:
                    raise ValueError("Transfer search needs at least 2 trials for zero/positive controls, or 0 for fixed training")
                choices = sorted(set([0.0] + [float(v) for v in policy.get("weight_choices", [0.0, 0.15])]))
                if any(not 0 <= v <= 1 for v in choices) or not any(v > 0 for v in choices):
                    raise ValueError("Collaboration requires valid zero and positive weight choices")
                identity = {"teacher": _checkpoint_hash(before["checkpoint"]),
                            "student": _checkpoint_hash(candidate["checkpoint"]),
                            "adapter": adapter.identity(), "alignment": compatibility.alignment,
                            "settings": policy}
                distributions = ({"weight": optuna.distributions.CategoricalDistribution(choices)}
                                 if search_trials else {})
                fixed_kd = {"weight": float(policy.get("weight", 0.15)), **policy.get("parameters", {})}
                distilled, collaboration = _search(
                    task, config, candidate["params"], directory / "distillation_search",
                    distributions, search_trials or 1, identity, seed,
                    int(policy["training_epochs"]), proposal, initial=candidate["checkpoint"],
                    teacher=before["checkpoint"], adapter=adapter, kd=fixed_kd)
                collaboration["search_enabled"] = bool(search_trials)
                distilled["promotion_eligible"] = compare_candidates(
                    distilled, candidate, float(policy.get("minimum_gain", 0.0)))
            winner, label = before, "champion"
            margin = float(config.get("research", {}).get("champion_min_improvement", 0.0))
            if compare_candidates(candidate, winner, margin):
                winner, label = candidate, "independent_challenger"
            if distilled and distilled["promotion_eligible"] and compare_candidates(distilled, winner, margin):
                winner, label = distilled, "distilled_challenger"
            entry = {"round_idx": round_idx, "status": "collaborated" if collaboration else "no_collaboration",
                     "champion_before": before, "challenger": candidate, "admission": admission,
                     "independent_search": search, "collaboration": collaboration,
                     "distilled_challenger": distilled,
                     "selection": {"winner": label, "reason": "directed primary metric comparison"}}
        entry["champion_after"] = winner
        recorded = memory.record_round(entry)
        if before is None or winner is not before:
            memory.promote(winner, round_idx, entry["selection"]["reason"])
        (directory / "round_summary.json").write_text(json.dumps(recorded, indent=2), encoding="utf-8")
        from engine.analysis import write_round_analysis
        write_round_analysis(recorded, str(directory), memory.filepath)
        return recorded
    except Exception as exc:
        # Preserve evidence of failed attempts, never manufacture a completed metric.
        if not any(r["round_idx"] == round_idx for r in memory.get_all_rounds()):
            failure = memory.record_failure(round_idx, "task_training", {"proposal": proposal}, exc)
            (directory / "round_summary.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
        raise
