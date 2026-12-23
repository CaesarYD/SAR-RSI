"""Feature-pyramid distillation for object-detection collaboration."""

from __future__ import annotations

import copy
import datetime
import math
import os
import time
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F

from strategies.components import (
    build_optimizer,
    get_loss_regularization_strategy,
    get_optimization_strategy,
)
from tasks.distillation import (
    CompatibilityReport,
    LossReport,
    OutputDistillationAdapter,
)
from tasks.detection.heads import DETECTION_HEAD_TO_CLASS
from tasks.detection.trainer import apply_detection_finetuning, evaluate_det
from util import misc
from util.lr_decay import param_groups_lrd_det
from util.misc import NativeScalerWithGradNormCount as NativeScaler


class DetectionFPNFeatureAdapter(OutputDistillationAdapter):
    """Align same-image FPN features without assuming aligned proposals."""

    id = "detection_fpn_feature_mse"
    version = 1
    semantic_fields = ("labels", "num_classes", "feature_channels")

    def identity(self):
        return {
            **super().identity(),
            "normalization": "mean_of_levelwise_channel_normalized_squared_l2",
            "projection": "bilinear_spatial_alignment_no_channel_projection",
            "sample_selection": "all_images_all_shared_pyramid_levels",
        }

    @staticmethod
    def _levels(features):
        if isinstance(features, Mapping):
            return {str(key): value for key, value in features.items()}
        if isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
            return {str(index): value for index, value in enumerate(features)}
        if torch.is_tensor(features):
            return {"0": features}
        raise ValueError("Detection distillation requires tensor pyramid features")

    def loss_from_outputs(self, student, teacher, valid_mask=None,
                          config=None, alignment=None):
        student_levels = self._levels(student)
        teacher_levels = self._levels(teacher)
        shared = [key for key in student_levels if key in teacher_levels]
        if not shared:
            raise ValueError("Teacher and student expose no shared feature levels")
        terms = {}
        valid_units = 0
        for key in shared:
            student_feature = student_levels[key]
            teacher_feature = teacher_levels[key].detach()
            if student_feature.ndim != 4 or teacher_feature.ndim != 4:
                raise ValueError("Detection feature levels must be [N,C,H,W]")
            if student_feature.shape[:2] != teacher_feature.shape[:2]:
                raise ValueError(
                    f"Feature level {key} has incompatible batch/channel shapes: "
                    f"{tuple(student_feature.shape[:2])} vs "
                    f"{tuple(teacher_feature.shape[:2])}")
            if teacher_feature.shape[-2:] != student_feature.shape[-2:]:
                teacher_feature = F.interpolate(
                    teacher_feature, size=student_feature.shape[-2:],
                    mode="bilinear", align_corners=False)
            # Per-location channel normalization keeps large low-level maps or
            # raw activation magnitudes from dominating the pyramid average.
            student_normalized = F.normalize(student_feature, dim=1)
            teacher_normalized = F.normalize(teacher_feature, dim=1)
            level_loss = (student_normalized - teacher_normalized).square().sum(
                dim=1).mean()
            if not torch.isfinite(level_loss):
                raise ValueError(f"Non-finite distillation loss at level {key}")
            terms[f"level_{key}"] = level_loss
            valid_units += int(student_feature.shape[0]
                               * student_feature.shape[2]
                               * student_feature.shape[3])
        loss = torch.stack(list(terms.values())).mean()
        return LossReport(
            loss=loss, valid_units=valid_units,
            normalization="mean_of_levelwise_channel_normalized_squared_l2",
            terms=terms)


def detection_output_signature(args):
    """Semantic contract shared by all registered 256-channel FPN heads."""
    return {
        "task": "object_detection",
        "labels": list(getattr(args, "detection_category_ids", []) or []),
        "num_classes": int(getattr(args, "nb_classes", 0)),
        "feature_channels": 256,
        "feature_interface": "backbone_pyramid_nchw",
    }


def _candidate_args(base_args, candidate):
    args = copy.deepcopy(base_args)
    args.finetune_method = candidate["method"]
    for source in (candidate.get("args", {}), candidate.get("params", {})):
        for key, value in source.items():
            setattr(args, key, value)
    head = DETECTION_HEAD_TO_CLASS.get(getattr(args, "detection_head", None))
    if head is None:
        raise ValueError(f"Unknown detection head {getattr(args, 'detection_head', None)!r}")
    head_params = dict(getattr(args, "detection_head_params", {}) or {})
    for key in head.get_parameter_specs():
        if hasattr(args, key):
            head_params[key] = getattr(args, key)
    missing = sorted(set(head.required_parameters()).difference(head_params))
    if missing:
        raise ValueError(f"Detection-head configuration is missing {missing}")
    args.detection_head_params = head_params
    return args


def _build_model(base_args, candidate, device):
    args = _candidate_args(base_args, candidate)
    model = DETECTION_HEAD_TO_CLASS[args.detection_head].build_model(args)
    apply_detection_finetuning(model, args)
    checkpoint = torch.load(
        candidate["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.to(device), args


def _move_batch(batch, device):
    images, targets = batch
    images = [image.to(device, non_blocking=True) for image in images]
    targets = [{
        key: (value.to(device, non_blocking=True)
              if torch.is_tensor(value) else value)
        for key, value in target.items()
    } for target in targets]
    return images, targets


class DetectionFeatureDistillationTrainer:
    """Freeze the champion and train the challenger with supervised + FPN KD."""

    def __init__(self, base_args, champion, challenger, device=None,
                 distill_weight=0.15):
        self.base_args = base_args
        self.champion = champion
        self.challenger = challenger
        self.device = device or torch.device(base_args.device)
        self.distill_weight = float(distill_weight)
        if not 0.0 <= self.distill_weight <= 1.0:
            raise ValueError("collab_distill_weight must be in [0, 1]")
        self.adapter = DetectionFPNFeatureAdapter()
        self.model_champion, self.args_champion = _build_model(
            base_args, champion, self.device)
        self.model_challenger, self.args_challenger = _build_model(
            base_args, challenger, self.device)
        compatibility = self.adapter.check_pair(
            detection_output_signature(self.args_champion),
            detection_output_signature(self.args_challenger))
        if not compatibility.supported:
            raise ValueError(
                f"Incompatible detection pair: {compatibility.reasons}")
        self.compatibility = compatibility
        self.model_champion.requires_grad_(False)
        self.model_champion.eval()
        self._teacher_features = None
        self._student_features = None
        self._teacher_hook = self.model_champion.backbone.register_forward_hook(
            lambda _module, _inputs, output: setattr(
                self, "_teacher_features", output))
        self._student_hook = self.model_challenger.backbone.register_forward_hook(
            lambda _module, _inputs, output: setattr(
                self, "_student_features", output))
        self.optimizer = None
        self.loss_scaler = None
        self.best_epoch = -1
        self.best_state = None

    def _state_model(self):
        return (self.model_challenger.module
                if hasattr(self.model_challenger, "module")
                else self.model_challenger)

    def _full_state(self):
        return {key: value.detach().cpu().clone()
                for key, value in self._state_model().state_dict().items()}

    def _ensure_optimizer(self):
        if self.optimizer is not None:
            return
        learning_rate = getattr(self.args_challenger, "lr", None)
        if learning_rate is None:
            effective_batch = (self.args_challenger.batch_size
                               * self.args_challenger.accum_iter
                               * misc.get_world_size())
            learning_rate = float(getattr(
                self.args_challenger, "blr", 5e-3)) * effective_batch / 256
        learning_rate *= float(getattr(self.base_args, "collab_lr_scale", 0.1))
        self.args_challenger.lr = learning_rate
        self.args_challenger.warmup_epochs = 0
        groups = param_groups_lrd_det(
            self.model_challenger,
            weight_decay=float(getattr(
                self.args_challenger, "weight_decay", 0.1)),
            layer_decay=float(getattr(
                self.args_challenger, "layer_decay", 0.7)))
        self.optimizer = build_optimizer(
            groups, self.args_challenger, learning_rate)
        self.loss_scaler = NativeScaler(enabled=bool(
            getattr(self.args_challenger, "amp", False)))
        if misc.get_world_size() > 1:
            self.model_challenger = torch.nn.parallel.DistributedDataParallel(
                self.model_challenger,
                device_ids=[getattr(self.base_args, "gpu", 0)])

    def evaluate(self, data_loader):
        champion = evaluate_det(
            self.model_champion, data_loader, self.device, self.args_champion)
        challenger = evaluate_det(
            self.model_challenger, data_loader, self.device,
            self.args_challenger)
        return {
            "champion_acc": float(champion["mAP"]),
            "challenger_acc": float(challenger["mAP"]),
            "ensemble_acc": None,
            "champion_metrics": champion,
            "challenger_metrics": challenger,
        }

    def train_one_epoch(self, data_loader, epoch):
        self.model_champion.eval()
        self.model_challenger.train(True)
        sampler = getattr(data_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        get_optimization_strategy(self.args_challenger).adjust_learning_rate(
            self.optimizer, epoch, self.args_challenger)
        self.optimizer.zero_grad()
        accumulate = int(getattr(self.args_challenger, "accum_iter", 1))
        use_amp = (bool(getattr(self.args_challenger, "amp", False))
                   and self.device.type == "cuda")
        total_supervised = total_kd = 0.0
        distilled_units = batches = 0
        for step, batch in enumerate(data_loader):
            images, targets = _move_batch(batch, self.device)
            self._teacher_features = self._student_features = None
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                self.model_champion(images)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = self.model_challenger(images, targets)
                loss_dict = get_loss_regularization_strategy(
                    self.args_challenger).reweight_loss_dict(
                        loss_dict, self.args_challenger)
                supervised = sum(loss_dict.values())
                if self._teacher_features is None or self._student_features is None:
                    raise RuntimeError("Detection backbone hooks produced no features")
                report = self.adapter.loss_from_outputs(
                    self._student_features, self._teacher_features)
                loss = (supervised + self.distill_weight * report.loss) / accumulate
            finite = torch.tensor(
                1.0 if math.isfinite(float(loss.detach())) else 0.0,
                device=self.device)
            if misc.get_world_size() > 1:
                torch.distributed.all_reduce(
                    finite, op=torch.distributed.ReduceOp.MIN)
            if finite.item() < 0.5:
                raise RuntimeError("Non-finite detection collaboration loss")
            update = ((step + 1) % accumulate == 0
                      or step + 1 == len(data_loader))
            self.loss_scaler(
                loss, self.optimizer,
                clip_grad=getattr(self.args_challenger, "clip_grad", None),
                parameters=self.model_challenger.parameters(),
                create_graph=False, update_grad=update)
            if update:
                self.optimizer.zero_grad()
            total_supervised += float(supervised.detach())
            total_kd += float(report.loss.detach())
            distilled_units += report.valid_units
            batches += 1
        return {
            "supervised_loss": total_supervised / max(batches, 1),
            "distillation_loss": total_kd / max(batches, 1),
            "distilled_units": distilled_units,
        }

    def train(self, train_loader, val_loader, num_epochs, eval_every=1,
              **_unused):
        num_epochs = int(num_epochs)
        if num_epochs < 1:
            raise ValueError("collaboration num_epochs must be at least 1")
        eval_every = max(1, int(eval_every))
        self.args_challenger.epochs = num_epochs
        self._ensure_optimizer()
        initial = self.evaluate(val_loader)
        best = initial
        self.best_state = self._full_state()
        stats = {"distillation_loss": 0.0, "distilled_units": 0}
        start = time.time()
        for epoch in range(num_epochs):
            stats = self.train_one_epoch(train_loader, epoch)
            if (epoch + 1) % eval_every == 0 or epoch + 1 == num_epochs:
                current = self.evaluate(val_loader)
                if current["challenger_acc"] > best["challenger_acc"]:
                    best = current
                    self.best_epoch = epoch
                    self.best_state = self._full_state()
                if misc.is_main_process():
                    print(
                        f"Detection KD epoch {epoch}: "
                        f"challenger mAP={current['challenger_acc']:.4f} "
                        f"kd={stats['distillation_loss']:.6f}")
        self._state_model().load_state_dict(self.best_state, strict=True)
        best = self.evaluate(val_loader)
        if misc.is_main_process():
            print("Detection collaboration time: " + str(
                datetime.timedelta(seconds=int(time.time() - start))))
        return {
            **best,
            "best_epoch": self.best_epoch,
            "epochs_requested": num_epochs,
            "epochs_run": num_epochs,
            "early_stopping": False,
            "distillation_mode": "fpn_feature_mse",
            "distill_weight": self.distill_weight,
            "distill_temperature": None,
            "last_distillation_loss": stats["distillation_loss"],
            "distilled_units_last_epoch": stats["distilled_units"],
            "adapter": self.adapter.identity(),
        }

    def save_challenger(self, path, metadata=None):
        if misc.is_main_process():
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            torch.save({
                "model": self.best_state or self._full_state(),
                "method": self.challenger["method"],
                "params": self.challenger["params"],
                "best_epoch": self.best_epoch,
                "output_signature": detection_output_signature(
                    self.args_challenger),
                "adapter": self.adapter.identity(),
                "metadata": metadata or {},
            }, path)
        if misc.get_world_size() > 1:
            torch.distributed.barrier()
        return path
