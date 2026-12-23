"""Adapter exposing the existing image-classification path as a task plugin."""

from __future__ import annotations

from trainer.engine_tune import evaluate
from models.registry import build_model, load_pretrained_checkpoint
from tasks.registry import MetricReport, TrainingResult, register_task
from pathlib import Path
from util.datasets_for_tune import build_dataset_for_protocol


class ClassificationTask:
    id = "image_classification"
    contract_files = (
        Path(__file__).with_name("collaboration.py"),
        Path(__file__).parents[2] / "trainer" / "distillation_trainer.py",
        Path(__file__).parents[2] / "trainer" / "collaboration_search.py",
    )

    def strategy_schema(self):
        from tasks.strategy_schema import legacy_strategy_schema
        return legacy_strategy_schema()

    def distillation_adapters(self):
        from tasks.distillation import ClassificationDistillationAdapter
        adapter = ClassificationDistillationAdapter()
        return {adapter.id: adapter}

    def evaluate_pair(self, *args, **kwargs):
        from tasks.classification.collaboration import evaluate_pair
        return evaluate_pair(*args, **kwargs)

    def train(self, request):
        from engine.cli_args import get_args_parser
        from engine.config import apply_experiment_config
        from trainer.optuna_objective import run_fixed_training
        from engine.metrics import report_from_args
        args = get_args_parser().parse_args([])
        apply_experiment_config(args, request.config)
        vars(args).update(request.parameters, seed=request.seed, epochs=request.epochs)
        if request.teacher_checkpoint:
            raise ValueError("Use the classification collaboration runner for paired training")
        if request.initial_checkpoint:
            args.finetune = request.initial_checkpoint
        result = run_fixed_training(args, request.directory, "best.pth")
        return TrainingResult(report_from_args(result["accuracy"], args),
                              result["checkpoint"], request.parameters, result)

    def restore(self, checkpoint, args=None):
        from trainer.distillation_trainer import build_model_with_checkpoint
        if args is None:
            raise ValueError("Classification restore requires the frozen model configuration")
        return build_model_with_checkpoint(args, args.finetune_method, vars(args),
                                           checkpoint, args.device)[0]

    def preflight(self, protocol):
        return {}

    def validate_config(self, config):
        dataset = config.get("dataset") or {}
        if not dataset.get("name"):
            raise ValueError("image_classification requires dataset.name")

    def build_data(self, args):
        return (build_dataset_for_protocol(True, args),
                build_dataset_for_protocol(False, args))

    def build_model(self, args):
        return build_model(args)

    def load_pretrained(self, model, args):
        return load_pretrained_checkpoint(model, args)

    def evaluate(self, model, loader, args):
        import torch
        result = evaluate(model=model, data_loader=loader,
                          device=torch.device(args.device),
                          use_tta=getattr(args, "tta", False),
                          use_amp=getattr(args, "amp", False))
        return MetricReport("top1_accuracy", float(result["acc1"]), scale="percentage",
                            metrics={key: float(value) for key, value in result.items()
                                     if isinstance(value, (int, float))})

    def smoke_test(self, args):
        # Existing four-space validation owns the detailed one-batch check.
        return None

    def supports_distillation(self, champion=None, challenger=None):
        return True


register_task(ClassificationTask())
