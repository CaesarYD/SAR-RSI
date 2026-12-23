"""Safe one-way collaboration from a frozen champion to a challenger."""

from __future__ import annotations

import copy
import datetime
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import util.lr_decay as lrd
import util.lr_sched as lr_sched
import util.misc as misc
from strategies.components import configure_model_for_finetuning
from models.registry import build_model
from strategies.components import build_batch_mixer, build_criterion, build_optimizer
from tasks.distillation import ClassificationDistillationAdapter
from trainer.checkpoint_state import trainable_state_with_buffers


def soft_distillation_loss(
        student_logits, teacher_logits, temperature=3.0):
    """Match the frozen teacher distribution on every collaboration sample."""
    return ClassificationDistillationAdapter().loss_from_outputs(
        student_logits, teacher_logits, config={"temperature": temperature}).loss


def build_model_with_checkpoint(
        base_args, method_name, params, checkpoint_path, device):
    args = copy.deepcopy(base_args)
    args.finetune_method = method_name
    for name, value in params.items():
        setattr(args, name, value)

    model = build_model(args)
    model = configure_model_for_finetuning(model, args)
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint)
        missing, unexpected = model.load_state_dict(state, strict=False)
        trainable = {name for name, parameter in model.named_parameters()
                     if parameter.requires_grad}
        missing_trainable = sorted(trainable.intersection(missing))
        if missing_trainable:
            raise ValueError(
                f"Checkpoint {checkpoint_path} misses trainable tensors: "
                f"{missing_trainable[:5]}")
        if unexpected:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has unexpected tensors: "
                f"{unexpected[:5]}")
    model.to(device)
    return model, args


class ChampionChallengerTrainer:
    """Keep the champion frozen and update only the admitted challenger."""

    def __init__(
            self, base_args, champion, challenger, distill_weight=0.15,
            distill_temperature=3.0, device=None):
        self.base_args = base_args
        self.champion = champion
        self.challenger = challenger
        self.device = device or torch.device(base_args.device)
        self.distill_weight = float(distill_weight)
        self.distill_temperature = float(distill_temperature)
        self.adapter = ClassificationDistillationAdapter()
        if not 0.0 <= self.distill_weight <= 1.0:
            raise ValueError("collab_distill_weight must be in [0, 1]")

        self.model_champion, self.args_champion = build_model_with_checkpoint(
            base_args, champion["method"], champion["params"],
            champion["checkpoint"], self.device)
        self.model_challenger, self.args_challenger = build_model_with_checkpoint(
            base_args, challenger["method"], challenger["params"],
            challenger["checkpoint"], self.device)

        self.model_champion.requires_grad_(False)
        self.model_champion.eval()
        self.optimizer = None
        self.grad_scaler = None
        self.best_epoch = -1

    def _build_optimizer(self):
        effective_batch = (
            self.base_args.batch_size * self.base_args.accum_iter
            * misc.get_world_size())
        learning_rate = getattr(self.args_challenger, "lr", None)
        if learning_rate is None:
            learning_rate = (
                getattr(self.args_challenger, "blr", 5e-3)
                * effective_batch / 256)
        self.args_challenger.lr = learning_rate
        learning_rate *= float(
            getattr(self.base_args, "collab_lr_scale", 0.1))
        self.args_challenger.warmup_epochs = 0

        groups = lrd.param_groups_lrd(
            self.model_challenger,
            getattr(self.args_challenger, "weight_decay", 5e-4),
            no_weight_decay_list=self.model_challenger.no_weight_decay(),
            layer_decay=getattr(self.args_challenger, "layer_decay", 0.75),
        )
        return build_optimizer(groups, self.args_challenger, learning_rate)

    def _ensure_optimizer(self):
        if self.optimizer is None:
            self.optimizer = self._build_optimizer()
            use_amp = (
                bool(getattr(self.args_challenger, "amp", False))
                and self.device.type == "cuda")
            self.grad_scaler = torch.amp.GradScaler(
                "cuda", enabled=use_amp)

    def _trainable_state(self):
        return trainable_state_with_buffers(self.model_challenger)

    @staticmethod
    def _unpack(batch):
        if len(batch) == 4:
            champion_view, challenger_view, targets, indices = batch
            return champion_view, challenger_view, targets, indices
        raise ValueError("Collaboration batches require two views and stable indices")

    def train_one_epoch(self, data_loader, epoch, mixer=None):
        self.model_champion.eval()
        self.model_challenger.train(True)
        criterion = build_criterion(
            self.args_challenger, model=self.model_challenger,
            mixup_active=mixer is not None)
        accumulate = self.base_args.accum_iter
        self.optimizer.zero_grad()
        total_loss = 0.0
        total_kd = 0.0
        distilled_samples = 0
        use_amp = (
            bool(getattr(self.args_challenger, "amp", False))
            and self.device.type == "cuda")

        for step, batch in enumerate(data_loader):
            champion_view, challenger_view, targets, _indices = self._unpack(batch)
            if step % accumulate == 0:
                progress = step / len(data_loader) + epoch
                lr_sched.adjust_learning_rate(
                    self.optimizer, progress, self.args_challenger)

            champion_view = champion_view.to(self.device, non_blocking=True)
            challenger_view = challenger_view.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            supervised_view, supervised_targets = challenger_view, targets
            if mixer is not None:
                supervised_view, supervised_targets = mixer(
                    challenger_view.clone(), targets)

            with torch.no_grad(), torch.amp.autocast(
                    "cuda", enabled=use_amp):
                teacher_logits = self.model_champion(champion_view)

            with torch.amp.autocast(
                    "cuda", enabled=use_amp):
                student_logits = self.model_challenger(supervised_view)
                supervised_loss = criterion(
                    student_logits, supervised_targets)
                clean_student_logits = (
                    self.model_challenger(challenger_view)
                    if mixer is not None else student_logits)
                kd_loss = soft_distillation_loss(
                    clean_student_logits, teacher_logits,
                    self.distill_temperature)
                loss = (
                    (1.0 - self.distill_weight) * supervised_loss
                    + self.distill_weight * kd_loss) / accumulate

            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Non-finite collaboration loss: {loss.item()}")
            update = ((step + 1) % accumulate == 0
                      or step + 1 == len(data_loader))
            self.grad_scaler.scale(loss).backward()
            if update:
                self.grad_scaler.unscale_(self.optimizer)
                clip = getattr(
                    self.args_challenger, "clip_grad",
                    self.base_args.clip_grad)
                if clip is not None and clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model_challenger.parameters(), clip)
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()
                self.optimizer.zero_grad()
            total_loss += supervised_loss.item()
            total_kd += kd_loss.item()
            distilled_samples += targets.numel()

        count = max(len(data_loader), 1)
        return {
            "supervised_loss": total_loss / count,
            "distillation_loss": total_kd / count,
            "distilled_samples": distilled_samples,
        }

    @torch.no_grad()
    def evaluate(self, data_loader):
        self.model_champion.eval()
        self.model_challenger.eval()
        correct_champion = 0
        correct_challenger = 0
        correct_ensemble = 0
        total = 0
        use_amp = (
            bool(getattr(self.args_challenger, "amp", False))
            and self.device.type == "cuda")
        for batch in data_loader:
            images, targets = batch[0], batch[-1]
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.amp.autocast(
                    "cuda", enabled=use_amp):
                champion_logits = self.model_champion(images)
                challenger_logits = self.model_challenger(images)
            ensemble = (
                F.softmax(champion_logits, -1)
                + F.softmax(challenger_logits, -1)) / 2
            correct_champion += champion_logits.argmax(-1).eq(targets).sum().item()
            correct_challenger += challenger_logits.argmax(-1).eq(targets).sum().item()
            correct_ensemble += ensemble.argmax(-1).eq(targets).sum().item()
            total += targets.numel()
        return {
            "champion_acc": 100 * correct_champion / total,
            "challenger_acc": 100 * correct_challenger / total,
            "ensemble_acc": 100 * correct_ensemble / total,
        }

    def train(
            self, train_loader, val_loader, num_epochs, eval_every=30,
            pilot_epochs=None, min_pilot_gain=0.0):
        """Run the complete soft-distillation budget without early stopping.

        ``pilot_epochs`` and ``min_pilot_gain`` remain accepted only so older
        launch scripts do not fail; they no longer alter training.
        """
        num_epochs = int(num_epochs)
        if num_epochs < 1:
            raise ValueError("collaboration num_epochs must be at least 1")
        eval_every = max(1, int(eval_every))
        _ = pilot_epochs, min_pilot_gain
        self.args_challenger.epochs = num_epochs
        self._ensure_optimizer()
        mixer = build_batch_mixer(self.args_challenger)
        initial = self.evaluate(val_loader)
        best = dict(initial)
        best_state = self._trainable_state()
        self.best_epoch = -1
        epochs_run = 0
        start = time.time()
        for epoch in range(num_epochs):
            stats = self.train_one_epoch(train_loader, epoch, mixer)
            epochs_run = epoch + 1
            if ((epoch + 1) % eval_every == 0
                    or epoch == num_epochs - 1):
                current = self.evaluate(val_loader)
                if current["challenger_acc"] > best["challenger_acc"]:
                    best = current
                    self.best_epoch = epoch
                    best_state = self._trainable_state()
                print(
                    f"Epoch {epoch}: challenger={current['challenger_acc']:.2f}% "
                    f"ensemble={current['ensemble_acc']:.2f}% "
                    f"kd={stats['distillation_loss']:.4f}")
        self.model_challenger.load_state_dict(best_state, strict=False)
        self.model_challenger.to(self.device)
        best = self.evaluate(val_loader)
        print(
            "Collaboration time: "
            f"{datetime.timedelta(seconds=int(time.time() - start))}")
        return {
            **best,
            "best_epoch": self.best_epoch,
            "epochs_requested": num_epochs,
            "epochs_run": epochs_run,
            "early_stopping": False,
            "pilot": None,
            "continued_after_pilot": True,
            "distillation_mode": "full_batch_soft",
            "distill_weight": self.distill_weight,
            "distill_temperature": self.distill_temperature,
            "last_distillation_loss": stats["distillation_loss"],
            "distilled_samples_last_epoch": stats["distilled_samples"],
            "adapter": self.adapter.identity(),
        }

    def save_challenger(self, path, metadata=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "model": self._trainable_state(),
            "method": self.challenger["method"],
            "params": self.challenger["params"],
            "best_epoch": self.best_epoch,
            "metadata": metadata or {},
        }, path)
        return path
