import copy
import datetime
import hashlib
import math
import os
import json

import optuna
import torch

from models.registry import build_model
from strategies.components import METHOD_TO_CLASS, configure_model_for_finetuning
from trainer.engine_tune import train_one_epoch, evaluate
from trainer.checkpoint_state import trainable_state_with_buffers
from engine.search_spaces import compose_search_space, trial_params_to_namespace
from util import misc
from util.optuna_utils import log_trial_to_results_tsv, generate_study_report
from strategies.components import (
    build_optimizer, build_criterion, build_batch_mixer,
    get_loss_regularization_strategy)


@torch.no_grad()
def evaluate_per_class(
        data_loader, model, device, num_classes, use_amp=False):
    model.eval()
    correct = [0] * num_classes
    totals = [0] * num_classes
    for batch in data_loader:
        images, targets = batch[0], batch[-1]
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(
                "cuda", enabled=bool(use_amp) and device.type == "cuda"):
            predictions = model(images).argmax(dim=-1)
        for class_idx in range(num_classes):
            mask = targets.eq(class_idx)
            totals[class_idx] += int(mask.sum().item())
            correct[class_idx] += int(
                predictions[mask].eq(targets[mask]).sum().item())
    accuracy = [
        100.0 * hits / total if total else 0.0
        for hits, total in zip(correct, totals)]
    return {"accuracy": accuracy, "totals": totals}


def create_objective(base_args, method_name, device):
    method_cls = METHOD_TO_CLASS[method_name]
    search_space = compose_search_space(method_cls, base_args)
    fixed_params = set(getattr(base_args, "fixed_strategy_params", ()))
    if fixed_params:
        search_space = {k: v for k, v in search_space.items() if k not in fixed_params}

    def objective(trial):
        trial_args = trial_params_to_namespace(trial, search_space, base_args)
        try:
            get_loss_regularization_strategy(trial_args).validate_args(trial_args)
        except ValueError as exc:
            raise optuna.TrialPruned(str(exc)) from exc


        # Safety: ensure gradient clipping is set to prevent NaN from killing the study
        if trial_args.clip_grad is None:
            trial_args.clip_grad = 1.0

        # Compute derived LR
        eff_batch_size = trial_args.batch_size * trial_args.accum_iter
        if trial_args.lr is None:
            trial_args.lr = trial_args.blr * eff_batch_size / 256

        # Build dataset (only once per trial)
        from util.datasets_for_tune import build_dataset_for_protocol
        dataset_train = build_dataset_for_protocol(
            is_train=True, args=trial_args)
        dataset_val = build_dataset_for_protocol(
            is_train=False, args=trial_args)

        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=trial_args.batch_size,
            num_workers=trial_args.num_workers,
            pin_memory=trial_args.pin_mem,
            drop_last=False,
        )
        data_loader_val = torch.utils.data.DataLoader(
            dataset_val, sampler=sampler_val,
            batch_size=trial_args.batch_size,
            num_workers=trial_args.num_workers,
            pin_memory=trial_args.pin_mem,
            drop_last=False,
        )

        mixup_fn = build_batch_mixer(trial_args)
        # Build fresh model
        model = build_model(trial_args)
        model = configure_model_for_finetuning(model, trial_args)
        model.to(device)

        # Build optimizer
        import util.lr_decay as lrd
        from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
        from util.misc import NativeScalerWithGradNormCount as NativeScaler

        param_groups = lrd.param_groups_lrd(
            model, trial_args.weight_decay,
            no_weight_decay_list=model.no_weight_decay(),
            layer_decay=trial_args.layer_decay,
        )
        optimizer = build_optimizer(param_groups, trial_args, trial_args.lr)
        loss_scaler = NativeScaler(
            enabled=bool(getattr(trial_args, "amp", False)))

        criterion = build_criterion(
            trial_args, model=model, mixup_active=mixup_fn is not None)

        # Training loop with pruning
        best_acc1 = 0.0
        best_epoch = -1
        best_state = None
        save_checkpoint = bool(getattr(trial_args, 'save_trial_checkpoints', False))
        eval_every = max(1, int(getattr(trial_args, 'eval_every', 30)))

        try:
            for epoch in range(trial_args.epochs):
                try:
                    train_stats = train_one_epoch(
                        model, criterion, data_loader_train,
                        optimizer, device, epoch, loss_scaler,
                        trial_args.clip_grad, mixup_fn,
                        log_writer=None, args=trial_args,
                    )
                except SystemExit as exc:
                    if exc.code == 1:
                        raise optuna.TrialPruned() from exc
                    raise

                # Detect NaN/Inf loss and prune the trial
                loss_val = train_stats.get("loss", 0)
                if not math.isfinite(loss_val):
                    raise optuna.TrialPruned()

                should_eval = (
                    ((epoch + 1) % eval_every == 0)
                    or (epoch == trial_args.epochs - 1))
                if should_eval:
                    candidate_state = None
                    test_stats = evaluate(
                        data_loader_val, model, device,
                        use_amp=getattr(trial_args, "amp", False))
                    acc1 = test_stats["acc1"]
                    if save_checkpoint and candidate_state is None:
                        candidate_state = trainable_state_with_buffers(model)
                    if best_epoch < 0 or acc1 > best_acc1:
                        best_acc1 = acc1
                        best_epoch = epoch
                        best_state = candidate_state

                    trial.report(acc1, epoch)
                    if trial.should_prune():
                        raise optuna.TrialPruned()

            if (save_checkpoint and best_state is not None
                    and getattr(trial_args, "collect_per_class_metrics", False)):
                model.load_state_dict(best_state, strict=False)
                class_metrics = evaluate_per_class(
                    data_loader_val, model, device, trial_args.nb_classes,
                    use_amp=getattr(trial_args, "amp", False))
                trial.set_user_attr(
                    "per_class_accuracy", class_metrics["accuracy"])
                trial.set_user_attr(
                    "per_class_totals", class_metrics["totals"])

            if save_checkpoint and best_state is not None:
                checkpoint_dir = os.path.abspath(trial_args.trial_checkpoint_dir)
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(
                    checkpoint_dir, f"trial_{trial.number:04d}_best.pth")
                torch.save({
                    "model": best_state,
                    "method": method_name,
                    "params": vars(trial_args),
                    "best_epoch": best_epoch,
                    "accuracy": best_acc1,
                }, checkpoint_path)
                trial.set_user_attr("checkpoint_path", checkpoint_path)
                trial.set_user_attr("best_epoch", best_epoch)
        finally:
            # Free GPU memory
            del model, optimizer, loss_scaler, criterion
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return best_acc1

    return objective


class _FixedTrainingTrial:
    """Minimal trial interface used to reuse the independent trainer sans search."""

    number = 0

    def __init__(self):
        self.user_attrs = {}

    def _suggest(self, name, distribution):
        raise AssertionError(
            f"Fixed training unexpectedly requested parameter {name!r}: "
            f"{distribution!r}")

    def report(self, value, step):
        del value, step

    def should_prune(self):
        return False

    def set_user_attr(self, name, value):
        self.user_attrs[name] = value


def run_fixed_training(args, checkpoint_dir, checkpoint_name):
    """Train one fully specified candidate without creating an Optuna study."""
    fixed_args = copy.deepcopy(args)
    method_cls = METHOD_TO_CLASS[fixed_args.finetune_method]
    remaining_search = compose_search_space(method_cls, fixed_args)
    fixed_args.fixed_strategy_params = tuple(sorted(
        set(getattr(fixed_args, "fixed_strategy_params", ()))
        | set(remaining_search)))
    fixed_args.save_trial_checkpoints = True
    fixed_args.collect_per_class_metrics = True
    fixed_args.trial_checkpoint_dir = os.path.abspath(checkpoint_dir)
    os.makedirs(fixed_args.trial_checkpoint_dir, exist_ok=True)

    trial = _FixedTrainingTrial()
    accuracy = create_objective(
        fixed_args, fixed_args.finetune_method,
        torch.device(fixed_args.device))(trial)
    generated = trial.user_attrs.get("checkpoint_path")
    if not generated or not os.path.isfile(generated):
        raise RuntimeError("Fixed training did not produce a reusable checkpoint")
    checkpoint = os.path.join(
        fixed_args.trial_checkpoint_dir, checkpoint_name)
    os.replace(generated, checkpoint)
    return {
        "accuracy": float(accuracy),
        "best_epoch": int(trial.user_attrs.get("best_epoch", -1)),
        "checkpoint": checkpoint,
        "per_class_accuracy": trial.user_attrs.get(
            "per_class_accuracy", []),
        "per_class_totals": trial.user_attrs.get("per_class_totals", []),
    }


def create_pruner(pruner_name):
    if pruner_name == "median":
        return optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=10,
            interval_steps=5,
        )
    elif pruner_name == "successive":
        return optuna.pruners.SuccessiveHalvingPruner()
    else:
        return optuna.pruners.NopPruner()


def create_sampler(args, search_space, seed=None):
    del search_space
    seed = args.seed if seed is None else seed
    if args.sampler == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed, multivariate=True)


def _resume_seed(base_seed, study_name, existing_trials):
    payload = f"{base_seed}:{study_name}:{existing_trials}".encode("utf-8")
    offset = int(hashlib.sha256(payload).hexdigest()[:8], 16)
    return (int(base_seed) + offset) % (2 ** 32)


def _existing_trial_count(storage, study_name):
    try:
        return len(optuna.load_study(
            study_name=study_name, storage=storage).trials)
    except KeyError:
        return 0


def _effective_trial_count(storage, study_name):
    """Trials counting toward the n_trials budget (COMPLETE + PRUNED)."""
    try:
        trials = optuna.load_study(
            study_name=study_name, storage=storage).trials
    except KeyError:
        return 0
    effective = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
    }
    return sum(trial.state in effective for trial in trials)

def _stagnation_callback(args):
    patience = int(getattr(args, "optuna_stagnation_patience", 6))
    minimum_trials = int(getattr(
        args, "optuna_min_trials_before_stop", 12))
    minimum_gain = float(getattr(
        args, "optuna_stagnation_min_gain", 0.1))
    direction = getattr(args, "metric_direction", "maximize")

    def callback(study, _trial):
        completed = [
            trial for trial in study.trials
            if (trial.state == optuna.trial.TrialState.COMPLETE
                and trial.value is not None)]
        if patience <= 0 or len(completed) < max(minimum_trials, patience + 1):
            return
        previous = completed[:-patience]
        recent = completed[-patience:]
        if not previous:
            return
        reducer = max if direction == "maximize" else min
        previous_best = reducer(float(trial.value) for trial in previous)
        recent_best = reducer(float(trial.value) for trial in recent)
        improved = (
            recent_best >= previous_best + minimum_gain
            if direction == "maximize"
            else recent_best <= previous_best - minimum_gain)
        if not improved:
            study.set_user_attr(
                "stopped_for_stagnation",
                {
                    "completed_trials": len(completed),
                    "patience": patience,
                    "minimum_gain": minimum_gain,
                    "previous_best": previous_best,
                    "recent_best": recent_best,
                })
            study.stop()

    return callback




def run_optuna_study(args, objective=None):
    """Run (or resume) one persistent Optuna study.

    ``objective`` is optional: when None the classification objective is
    built from ``args.finetune_method``; a task may pass its own objective
    (e.g. the detection objective) and only the study machinery is reused.

    Under torchrun (world_size > 1) rank 0 drives the study; follower ranks
    run a mirror loop of the objective (DDP collectives inside) without
    touching the study storage, so all ranks stay synchronized and the TPE
    sampler state lives in one place.
    """
    method_name = getattr(args, "finetune_method", "full")
    fixed_params = set(getattr(args, "fixed_strategy_params", ()))
    if objective is None:
        method_cls = METHOD_TO_CLASS[method_name]
        search_space = compose_search_space(method_cls, args)
        if fixed_params:
            search_space = {
                k: v for k, v in search_space.items() if k not in fixed_params}
    else:
        search_space = dict(getattr(args, "strategy_search_space", None) or {})

    print(f"=== Optuna study for method: {method_name} ===")
    if getattr(args, "strategy_name", None):
        print(f"Strategy: {args.strategy_name}")
        print(f"Strategy tags: {getattr(args, 'strategy_tags', '')}")
    if fixed_params:
        print(f"Fixed strategy params: {sorted(fixed_params)}")
    print(f"Search space: {search_space}")
    print(f"Sampler: {args.sampler}")

    storage = args.optuna_storage
    if isinstance(storage, str) and storage.startswith("sqlite:///"):
        sqlite_path = storage[len("sqlite:///"):]
        if sqlite_path and sqlite_path != ":memory:":
            os.makedirs(
                os.path.dirname(os.path.abspath(sqlite_path)), exist_ok=True)
    world_size = misc.get_world_size()
    study_name = args.study_name or f"{method_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if world_size > 1:
        # Followers must derive the identical study name (a per-rank timestamp
        # would diverge) and the same budget base from the shared database.
        # Rank 0 alone touches the SQLite storage: opening it from every rank
        # concurrently races optuna's alembic migration on a fresh DB
        # (UNIQUE constraint on alembic_version), and the followers only need
        # the master's answer.
        payload = [study_name, None]
        if misc.is_main_process():
            payload[1] = _existing_trial_count(storage, study_name)
        torch.distributed.broadcast_object_list(payload, src=0)
        study_name, existing_count = payload
    else:
        existing_count = _existing_trial_count(storage, study_name)

    # Schema check on rank 0 only (same storage-race reasoning), with the
    # verdict broadcast so followers fail identically instead of hanging at
    # their first objective broadcast.
    # This one-shot handoff applies only to the independent challenger study;
    # later collaboration studies in the same worker must not inherit it.
    controlled = os.environ.pop("AUTORESEARCH_ENQUEUED_TRIALS", None)
    schema_hash = getattr(args, "study_schema_hash", None)
    if schema_hash and controlled:
        schema_hash = hashlib.sha256(
            f"{schema_hash}|{controlled}".encode("utf-8")).hexdigest()
    schema_error = None
    if schema_hash and misc.is_main_process():
        try:
            stored = optuna.load_study(
                study_name=study_name, storage=storage
            ).user_attrs.get("study_schema_hash")
        except KeyError:
            stored = None
        if stored and stored != schema_hash:
            schema_error = (
                f"Study {study_name!r} has schema {stored!r}, not "
                f"{schema_hash!r}")
    if world_size > 1:
        verdict = [schema_error]
        torch.distributed.broadcast_object_list(verdict, src=0)
        schema_error = verdict[0]
    if schema_error:
        raise ValueError(schema_error)

    pruner = create_pruner(args.pruner)
    sampler = create_sampler(
        args, search_space,
        seed=_resume_seed(args.seed, study_name, existing_count))

    if world_size > 1 and not misc.is_main_process():
        # Follower ranks: mirror the master's trial loop. The objective
        # broadcasts trial params at the top and trains with DDP, so the loop
        # count locks to master; pruning is signalled through the objective's
        # broadcast and swallowed here. The trailing broadcast syncs any
        # master-side failure.
        trial_budget = int(args.n_trials)
        if controlled:
            trial_budget = max(2, trial_budget)
        if getattr(args, "n_trials_is_total", False):
            trial_budget = max(
                0, trial_budget - _effective_trial_count(storage, study_name))
        for _ in range(trial_budget):
            try:
                objective(None)
            except optuna.TrialPruned:
                pass
        payload = [None, None]
        torch.distributed.broadcast_object_list(payload, src=0)
        if payload[0] == "error":
            raise RuntimeError(payload[1])
        return None

    try:
        study = optuna.create_study(
            study_name=study_name,
            direction=getattr(args, "metric_direction", "maximize"),
            pruner=pruner,
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )
        if schema_hash and not study.user_attrs.get("study_schema_hash"):
            study.set_user_attr("study_schema_hash", schema_hash)
        before_numbers = {trial.number for trial in study.trials}
        if controlled and not study.trials:
            trials = json.loads(controlled)
            if not isinstance(trials, list) or len(trials) != 2:
                raise ValueError("Controlled contrast requires exactly two enqueued trials")
            for params in trials:
                if not isinstance(params, dict) or set(params) != set(search_space):
                    raise ValueError(
                        "Each controlled trial must pin the complete Optuna search space")
                study.enqueue_trial(params)

        device = torch.device(args.device)
        if objective is None:
            objective = create_objective(args, method_name, device)
        trial_budget = int(args.n_trials)
        if controlled:
            trial_budget = max(2, trial_budget)
        if getattr(args, "n_trials_is_total", False):
            effective_states = {
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.PRUNED,
            }
            effective_count = sum(
                trial.state in effective_states for trial in study.trials)
            trial_budget = max(0, trial_budget - effective_count)
        if trial_budget:
            # No stagnation callback under DDP: an early study.stop() would
            # run fewer objectives than the follower mirror loop, deadlocking
            # at the next broadcast. Trial-level pruning still applies.
            callbacks = () if world_size > 1 else [_stagnation_callback(args)]
            study.optimize(
                objective, n_trials=trial_budget, callbacks=callbacks)
        new_numbers = {
            trial.number for trial in study.trials
            if trial.number not in before_numbers}

        if getattr(args, "save_trial_checkpoints", False) and study.best_trial is not None:
            best_path = study.best_trial.user_attrs.get("checkpoint_path")
            for completed_trial in study.trials:
                if completed_trial.number not in new_numbers:
                    continue
                checkpoint_path = completed_trial.user_attrs.get("checkpoint_path")
                if (checkpoint_path and checkpoint_path != best_path
                        and os.path.isfile(checkpoint_path)):
                    os.remove(checkpoint_path)
            if not best_path:
                raise RuntimeError(
                    "Best Optuna trial has no checkpoint; use a fresh study name")

        # Log only the best trial to results.tsv
        if (study.best_trial is not None
                and study.best_trial.number in new_numbers):
            log_trial_to_results_tsv(
                study.best_trial, method_name, args, study=study,
                path=getattr(args, "results_file", "results.tsv"))

        # Print study report
        report = generate_study_report(study, sampler_name=args.sampler)
        print(report)

        # Save report to file
        report_path = os.path.join(args.output_dir, f"optuna_{method_name}_report.txt")
        os.makedirs(args.output_dir, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        if world_size > 1:
            payload = ["ok", None]
            torch.distributed.broadcast_object_list(payload, src=0)
        return study
    except Exception as exc:
        if world_size > 1:
            payload = ["error", f"{type(exc).__name__}: {exc}"]
            torch.distributed.broadcast_object_list(payload, src=0)
        raise
