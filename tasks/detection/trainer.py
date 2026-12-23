"""Detection training loop, evaluation, and Optuna objective.

Mirrors the classification trainer (``trainer/engine_tune.py`` +
``trainer/optuna_objective.py``) with the detector contract: batches are
lists of (image, target) pairs, the loss is the detector's own loss dict,
and the primary metric is COCO-style mAP.
"""

from __future__ import annotations

import copy
import math
import os
from types import SimpleNamespace

import numpy as np
import optuna
import torch

from engine.search_spaces import trial_params_to_namespace
from strategies.components import (
    build_optimizer,
    get_loss_regularization_strategy,
    get_optimization_strategy,
)
from trainer.optuna_objective import _FixedTrainingTrial
from util import misc
from util.lr_decay import param_groups_lrd_det
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from tasks.detection.data import build_ssdd_loaders
from tasks.detection.evaluate import (
    DetectionPrediction, evaluate_detection, pack_predictions, pack_targets,
    unpack_predictions, unpack_targets)


def apply_detection_finetuning(model, args):
    """Apply the task's structural fine-tuning method before checkpoint load."""
    method_name = getattr(args, "finetune_method", "full")
    if method_name not in {
            "lora_det", "lora_det_mlp", "lora_det_full", "bottleneck_det"}:
        return model
    from models.lora import (
        apply_bottleneck_to_backbone,
        apply_lora_to_backbone,
        apply_lora_to_full,
        apply_lora_to_mlp,
    )
    if method_name == "lora_det":
        apply_lora_to_backbone(
            model, rank=int(getattr(args, "lora_rank", 8)),
            alpha=float(getattr(args, "lora_alpha", 16.0)))
    elif method_name == "lora_det_mlp":
        apply_lora_to_mlp(
            model, rank=int(getattr(args, "lora_rank", 8)),
            alpha=float(getattr(args, "lora_alpha", 16.0)))
    elif method_name == "lora_det_full":
        apply_lora_to_full(
            model, rank=int(getattr(args, "lora_rank", 8)),
            alpha=float(getattr(args, "lora_alpha", 16.0)))
    else:
        apply_bottleneck_to_backbone(
            model, dim=int(getattr(args, "bn_dim", 256)))
    return model


def train_one_epoch_det(model, data_loader, optimizer, device, epoch,
                        loss_scaler, max_norm, args):
    """One detection training epoch (detector loss dict, accum, LR schedule)."""
    model.train(True)
    if hasattr(data_loader.sampler, "set_epoch"):
        # DistributedSampler: reshuffle the per-rank shards every epoch.
        data_loader.sampler.set_epoch(epoch)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter(
        'lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    accum_iter = int(getattr(args, "accum_iter", 1))
    use_amp = bool(getattr(args, 'amp', False)) and device.type == 'cuda'

    get_optimization_strategy(args).adjust_learning_rate(
        optimizer, epoch, args)
    optimizer.zero_grad()

    for step, (images, targets) in enumerate(
            metric_logger.log_every(data_loader, 2, header)):
        images = [im.to(device, non_blocking=True) for im in images]
        targets = [{
            key: (value.to(device, non_blocking=True)
                  if torch.is_tensor(value) else value)
            for key, value in target.items()
        } for target in targets]

        with torch.amp.autocast('cuda', enabled=use_amp):
            loss_dict = model(images, targets)
            loss_dict = get_loss_regularization_strategy(
                args).reweight_loss_dict(loss_dict, args)
            losses = sum(loss for loss in loss_dict.values())

        loss_value = float(losses.item())
        if misc.get_world_size() > 1:
            # Each rank trains its own shard, so losses differ per rank;
            # all ranks must stop together or the next collective desyncs.
            finite = torch.tensor(
                1.0 if math.isfinite(loss_value) else 0.0, device=device)
            torch.distributed.all_reduce(
                finite, op=torch.distributed.ReduceOp.MIN)
            finite = finite.item() > 0.5
        else:
            finite = math.isfinite(loss_value)
        if not finite:
            print(f"Loss is {loss_value}, stopping training")
            raise SystemExit(1)

        losses /= accum_iter
        loss_scaler(
            losses, optimizer, clip_grad=max_norm,
            parameters=model.parameters(), create_graph=False,
            update_grad=(step + 1) % accum_iter == 0)
        if (step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        metric_logger.update(loss=loss_value)
        metric_logger.update(**{
            key: float(value.item()) for key, value in loss_dict.items()})
        metric_logger.update(lr=max(group['lr'] for group in optimizer.param_groups))

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {key: meter.global_avg for key, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_det(model, data_loader, device, args):
    """Full validation pass; returns the COCO mAP metric dict.

    Under torchrun each rank evaluates its own shard of the test split; the
    predictions are gathered with all_gather_object and every rank computes
    the same mAP locally (evaluate_detection is pure and deterministic), so
    no second broadcast is needed. Masks are bit-packed before the gather:
    at 1024x1024 a full unpicked mask per detection would blow up system
    memory during evaluation (observed OOM at ~100 detections/image).
    """
    model.eval()
    predictions = {}
    targets = {}
    use_amp = bool(getattr(args, 'amp', False)) and device.type == 'cuda'
    for images, batch_targets in data_loader:
        images = [im.to(device, non_blocking=True) for im in images]
        with torch.amp.autocast('cuda', enabled=use_amp):
            outputs = model(images)
        for output, target in zip(outputs, batch_targets):
            image_id = int(target["image_id"])
            predictions[image_id] = DetectionPrediction(
                boxes=output["boxes"].cpu(),
                scores=output["scores"].cpu(),
                labels=output["labels"].cpu(),
                masks=(output["masks"].squeeze(1) > 0.5).cpu()
                if "masks" in output else None)
            targets[image_id] = {
                key: value.cpu() for key, value in target.items()
                if key != "image_id"}
    if misc.get_world_size() > 1:
        gathered_predictions = [None] * misc.get_world_size()
        gathered_targets = [None] * misc.get_world_size()
        torch.distributed.all_gather_object(
            gathered_predictions, pack_predictions(predictions))
        torch.distributed.all_gather_object(
            gathered_targets, pack_targets(targets))
        merged_predictions, merged_targets = {}, {}
        for rank_predictions, rank_targets in zip(
                gathered_predictions, gathered_targets):
            # Masks stay bit-packed: evaluate_detection unpacks lazily per
            # image while building the IoU cache.
            merged_predictions.update(unpack_predictions(rank_predictions))
            merged_targets.update(unpack_targets(rank_targets))
        return evaluate_detection(merged_predictions, merged_targets)
    return evaluate_detection(predictions, targets)


def _sync_head_params(trial_args, search_space):
    """Merge the fifth-space fixed and Optuna values for model construction."""
    head_params = dict(getattr(trial_args, "detection_head_params", {}) or {})
    from tasks.detection.heads import DETECTION_HEAD_TO_CLASS
    head_name = getattr(trial_args, "detection_head", None)
    head_cls = DETECTION_HEAD_TO_CLASS.get(head_name)
    if head_cls is None:
        raise ValueError(f"Unknown detection head {head_name!r}")
    for name in head_cls.get_parameter_specs():
        if name in search_space and hasattr(trial_args, name):
            head_params[name] = getattr(trial_args, name)
    missing = sorted(set(head_cls.required_parameters()).difference(head_params))
    if missing:
        raise ValueError(
            f"Detection-head configuration is missing required parameters: {missing}")
    trial_args.detection_head_params = head_params
    return trial_args


def create_detection_objective(base_args, device):
    """Optuna objective that trains a detector and returns mAP.

    Under torchrun (world_size > 1) the objective is rank-aware: the master
    rank computes the trial parameters from the Optuna trial and broadcasts
    them; every rank trains the same trial with DDP and evaluates its own
    shard (gathered in ``evaluate_det``), so all ranks return the same mAP.
    Only rank 0 touches the trial (report/prune/checkpoint); followers train
    with a stub ``trial=None`` from the mirror loop in ``run_optuna_study``.
    """
    search_space = dict(getattr(base_args, "strategy_search_space", None) or {})
    world_size = misc.get_world_size()
    is_master = misc.is_main_process()

    def objective(trial):
        # ---- trial parameters: rank 0 computes, broadcasts to all ranks ----
        if is_master:
            try:
                trial_args = trial_params_to_namespace(
                    trial, search_space, base_args)
                trial_args = _sync_head_params(trial_args, search_space)
                if getattr(trial_args, "clip_grad", None) is None:
                    trial_args.clip_grad = 1.0
                eff_batch_size = (
                    trial_args.batch_size * trial_args.accum_iter * world_size)
                if trial_args.lr is None:
                    trial_args.lr = trial_args.blr * eff_batch_size / 256
            except Exception as exc:
                if world_size > 1:
                    payload = ["error", repr(exc)]
                    torch.distributed.broadcast_object_list(payload, src=0)
                raise
            if world_size > 1:
                payload = ["ok", vars(trial_args)]
                torch.distributed.broadcast_object_list(payload, src=0)
        else:
            payload = [None, None]
            torch.distributed.broadcast_object_list(payload, src=0)
            if payload[0] == "error":
                raise RuntimeError(payload[1])
            trial_args = SimpleNamespace(**payload[1])

        from tasks.detection.heads import DETECTION_HEAD_TO_CLASS
        head_cls = DETECTION_HEAD_TO_CLASS[trial_args.detection_head]
        train_loader, val_loader = build_ssdd_loaders(
            trial_args, is_train=True)
        model = head_cls.build_model(trial_args)
        apply_detection_finetuning(model, trial_args)
        model.to(device)

        # Layer-decay groups MUST come from the unwrapped model: on a DDP
        # wrapper every name starts with "module." and the layer map breaks.
        param_groups = param_groups_lrd_det(
            model,
            weight_decay=float(getattr(trial_args, "weight_decay", 0.1)),
            layer_decay=float(getattr(trial_args, "layer_decay", 0.7)))
        optimizer = build_optimizer(param_groups, trial_args, trial_args.lr)
        loss_scaler = NativeScaler(
            enabled=bool(getattr(trial_args, "amp", False)))
        if world_size > 1:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[getattr(base_args, "gpu", 0)])
            try:
                # FP16 gradient compression during DDP allreduce, matching
                # the reference Fp16CompresssionHook.
                from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import (
                    fp16_compress_hook)
                model.register_comm_hook(
                    torch.distributed.distributed_c10d._get_default_group(),
                    fp16_compress_hook)
            except Exception as exc:  # pragma: no cover - optional hook
                print(f"[rank {misc.get_rank()}] FP16 comm hook disabled: "
                      f"{exc}")
        state_model = model.module if world_size > 1 else model

        eval_every = max(1, int(getattr(trial_args, "eval_every", 30)))
        best_mAP = 0.0
        best_mask_mAP = 0.0
        best_epoch = -1
        best_state = None
        try:
            for epoch in range(int(trial_args.epochs)):
                try:
                    train_one_epoch_det(
                        model, train_loader, optimizer, device, epoch,
                        loss_scaler, trial_args.clip_grad, trial_args)
                except SystemExit as exc:
                    if exc.code == 1:
                        raise optuna.TrialPruned() from exc
                    raise

                if (epoch + 1) % eval_every == 0 \
                        or epoch == int(trial_args.epochs) - 1:
                    result = evaluate_det(
                        model, val_loader, device, trial_args)
                    mAP = float(result["mAP"])
                    if is_master:
                        print(
                            f"Eval[trial {trial.number:04d}] epoch {epoch}: "
                            f"mAP={mAP:.4f} mAP50={result['mAP50']:.4f} "
                            f"mAP75={result['mAP75']:.4f}")
                    # mAP is identical on every rank (gathered eval); only the
                    # state-dict capture and trial bookkeeping are master-only.
                    # ``or best_state is None`` guarantees at least one capture
                    # even when mAP stays 0 (e.g. a very short run), so the
                    # fixed-training checkpoint is always produced.
                    if mAP > best_mAP or best_state is None:
                        best_mAP = mAP
                        best_mask_mAP = float(result.get("mask_mAP", 0.0))
                        best_epoch = epoch
                        if is_master:
                            best_state = {
                                key: value.detach().cpu().clone()
                                for key, value in
                                state_model.state_dict().items()}
                    # The prune decision is made on rank 0; all ranks must
                    # raise together or the next collective desyncs.
                    if is_master:
                        trial.report(mAP, epoch)
                        flag = [trial.should_prune()]
                    else:
                        flag = [False]
                    if world_size > 1:
                        torch.distributed.broadcast_object_list(flag, src=0)
                    if flag[0]:
                        raise optuna.TrialPruned()

            if (is_master
                    and getattr(trial_args, "save_trial_checkpoints", False)
                    and best_state is not None):
                checkpoint_dir = os.path.abspath(
                    trial_args.trial_checkpoint_dir)
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(
                    checkpoint_dir, f"trial_{trial.number:04d}_best.pth")
                torch.save({
                    "model": best_state,
                    "method": getattr(trial_args, "finetune_method", "full"),
                    "params": vars(trial_args),
                    "best_epoch": best_epoch,
                    "accuracy": best_mAP,
                    "mask_accuracy": best_mask_mAP,
                }, checkpoint_path)
                trial.set_user_attr("checkpoint_path", checkpoint_path)
                trial.set_user_attr("best_epoch", best_epoch)
                trial.set_user_attr("mask_accuracy", best_mask_mAP)
            if is_master:
                print(f"Trial {trial.number} finished: best mAP={best_mAP:.4f} "
                      f"@ epoch {best_epoch}")
        finally:
            del model, optimizer, loss_scaler
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return best_mAP

    return objective


def run_detection_fixed_training(args, checkpoint_dir, checkpoint_name):
    """Train one fully specified detector without creating an Optuna study.

    Under torchrun every rank trains the same fixed detector (DDP inside the
    objective); rank 0 moves the trial checkpoint into place and broadcasts
    the result dict so all ranks return identical values to the caller.
    """
    fixed_args = copy.deepcopy(args)
    # The fixed candidate has no tunable parameters: clear the search space
    # so the dummy trial never requests a suggestion.
    fixed_args.strategy_search_space = {}
    fixed_args.save_trial_checkpoints = True
    fixed_args.trial_checkpoint_dir = os.path.abspath(checkpoint_dir)
    os.makedirs(fixed_args.trial_checkpoint_dir, exist_ok=True)

    trial = _FixedTrainingTrial()
    accuracy = create_detection_objective(
        fixed_args, torch.device(fixed_args.device))(trial)

    world_size = misc.get_world_size()
    if world_size > 1:
        payload = [None, None]
        if misc.is_main_process():
            generated = trial.user_attrs.get("checkpoint_path")
            if not generated or not os.path.isfile(generated):
                payload = ["error", (
                    "Fixed detection training did not produce a reusable "
                    "checkpoint")]
            else:
                checkpoint = os.path.join(
                    fixed_args.trial_checkpoint_dir, checkpoint_name)
                os.replace(generated, checkpoint)
                payload = ["ok", {
                    "accuracy": float(accuracy),
                    "mask_accuracy": float(
                        trial.user_attrs.get("mask_accuracy", 0.0)),
                    "best_epoch": int(
                        trial.user_attrs.get("best_epoch", -1)),
                    "checkpoint": checkpoint,
                    "per_class_accuracy": [],
                    "per_class_totals": [],
                }]
        torch.distributed.broadcast_object_list(payload, src=0)
        if payload[0] == "error":
            raise RuntimeError(payload[1])
        return payload[1]

    generated = trial.user_attrs.get("checkpoint_path")
    if not generated or not os.path.isfile(generated):
        raise RuntimeError(
            "Fixed detection training did not produce a reusable checkpoint")
    checkpoint = os.path.join(fixed_args.trial_checkpoint_dir, checkpoint_name)
    os.replace(generated, checkpoint)
    return {
        "accuracy": float(accuracy),
        "mask_accuracy": float(
            trial.user_attrs.get("mask_accuracy", 0.0)),
        "best_epoch": int(trial.user_attrs.get("best_epoch", -1)),
        "checkpoint": checkpoint,
        "per_class_accuracy": [],
        "per_class_totals": [],
    }
