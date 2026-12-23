"""JSON tabular regression with deterministic CPU training and output-MSE KD."""
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from engine.metrics import MetricReport, compare_candidates
from tasks.distillation import RegressionDistillationAdapter
from tasks.registry import TrainingResult, register_task


class RegressionTask:
    id = "regression"
    generic_runtime = True
    supports_scratch = True

    def strategy_schema(self):
        return {"manifest_version": 2, "spaces": {
            "model": {
                "linear": {},
                "mlp": {"width": {"type": "int", "low": 2, "high": 128}}},
            "optimization": {"adam": {"lr": {"type": "float", "low": 1e-5, "high": 0.2}}},
        }, "component_parameters": {"model": "model", "optimization": "optimizer"}}

    def distillation_adapters(self):
        adapter = RegressionDistillationAdapter()
        return {adapter.id: adapter}

    def supports_distillation(self, champion=None, challenger=None):
        return True

    def validate_config(self, config):
        evaluation = config.get("evaluation", {})
        if evaluation.get("primary_metric") != "rmse" or evaluation.get("direction") != "minimize":
            raise ValueError("Regression requires rmse with direction=minimize")
        if evaluation.get("scale", "raw") != "raw":
            raise ValueError("Regression RMSE requires raw scale")
        if int(config.get("compute", {}).get("gpus_per_trial", 0)) > 1:
            raise ValueError("Reference regression task supports one device per trial")
        if float(config.get("dataset", {}).get("percent", 1.0)) != 1.0:
            raise ValueError("Reference regression requires an explicit train file for subsets")

    def _path(self, config, split):
        dataset = config["dataset"]
        return Path(dataset["root"]) / dataset.get(f"{split}_file", f"{split}.json")

    def _data(self, config, split):
        payload = json.loads(self._path(config, split).read_text(encoding="utf-8"))
        x, y = torch.tensor(payload["x"], dtype=torch.float32), torch.tensor(payload["y"], dtype=torch.float32)
        if y.ndim == 1:
            y = y[:, None]
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):
            raise ValueError("Regression data requires non-empty aligned x[N,D], y[N,K]")
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Regression data must be finite")
        return TensorDataset(x, y)

    def preflight(self, protocol):
        checks = {f"{split}_file": self._path(protocol, split).is_file()
                  for split in ("train", "validation")}
        checks["separate_train_validation"] = (
            self._path(protocol, "train").resolve() != self._path(protocol, "validation").resolve())
        if all(checks.values()):
            train, validation = self._data(protocol, "train"), self._data(protocol, "validation")
            checks["matching_dimensions"] = all(
                a.shape[1:] == b.shape[1:] for a, b in zip(train.tensors, validation.tensors))
        return checks

    def output_signature(self, config):
        outputs = self._data(config, "train").tensors[1].shape[1]
        return {"outputs": list(range(outputs)), "unit": config.get("evaluation", {}).get("unit", "")}

    def build_model(self, parameters):
        inputs, outputs = parameters["input_dim"], parameters["output_dim"]
        if parameters["model"] == "linear":
            return nn.Linear(inputs, outputs)
        if parameters["model"] == "mlp":
            return nn.Sequential(nn.Linear(inputs, parameters["width"]), nn.Tanh(),
                                 nn.Linear(parameters["width"], outputs))
        raise ValueError("Unknown regression architecture")

    def restore(self, checkpoint, args=None):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = self.build_model(payload["parameters"])
        model.load_state_dict(payload["model"], strict=True)
        return model

    def build_data(self, args):
        return self._data(args.resolved_config, "train"), self._data(args.resolved_config, "validation")

    def validation_loader(self, config):
        return DataLoader(self._data(config, "validation"), batch_size=32)

    def evaluate(self, model, loader, args):
        config = args if isinstance(args, dict) else args.resolved_config
        device = next(model.parameters()).device
        squared_error, count = 0.0, 0
        model.eval()
        with torch.no_grad():
            for x, y in loader:
                errors = (model(x.to(device)) - y.to(device)).square()
                squared_error += float(errors.sum())
                count += errors.numel()
        if not count:
            raise ValueError("Cannot evaluate an empty regression split")
        return MetricReport("rmse", (squared_error / count) ** 0.5, "minimize",
                            scale="raw", unit=config.get("evaluation", {}).get("unit", ""),
                            evaluation_protocol_id=config.get("protocol_hash", ""))

    def train(self, request):
        self.validate_config(request.config)
        torch.manual_seed(request.seed)
        train, validation = self._data(request.config, "train"), self._data(request.config, "validation")
        parameters = dict(request.parameters)
        parameters.update(input_dim=train.tensors[0].shape[1], output_dim=train.tensors[1].shape[1])
        if request.epochs < 1:
            raise ValueError("Training epochs must be positive")
        if request.initial_checkpoint:
            saved = torch.load(request.initial_checkpoint, map_location="cpu", weights_only=False)
            architecture = ("model", "input_dim", "output_dim") + (("width",) if parameters["model"] == "mlp" else ())
            if any(parameters.get(key) != saved["parameters"].get(key) for key in architecture):
                raise ValueError("Initial checkpoint architecture does not match candidate")
        model = self.restore(request.initial_checkpoint) if request.initial_checkpoint else self.build_model(parameters)
        device = torch.device(request.config.get("runtime", {}).get("device", "cpu"))
        model.to(device)
        teacher = None
        if request.teacher_checkpoint:
            if request.adapter is None:
                raise ValueError("Teacher requires a distillation adapter")
            teacher = self.restore(request.teacher_checkpoint).to(device).eval()
            teacher.requires_grad_(False)
            saved_teacher = torch.load(request.teacher_checkpoint, map_location="cpu", weights_only=False)
            compatibility = request.adapter.check_pair(
                saved_teacher.get("output_signature", {}), self.output_signature(request.config), request.config)
            if not compatibility.supported:
                raise ValueError(f"Incompatible teacher: {compatibility.reasons}")
        alpha = float(request.distillation.get("weight", 0.0))
        if not 0 <= alpha <= 1:
            raise ValueError("Distillation weight must be in [0,1]")
        batch_size = int(parameters.get("batch_size", 16))
        loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(request.seed))
        val_loader = DataLoader(validation, batch_size=batch_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(parameters["lr"]))
        best = self.evaluate(model, val_loader, request.config)
        best_state, best_epoch = copy.deepcopy(model.state_dict()), -1
        history = []
        for epoch in range(request.epochs):
            model.train()
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                output = model(x)
                supervised = (output - y).square().mean()
                loss = supervised
                if teacher is not None and alpha > 0:
                    with torch.no_grad():
                        target = teacher(x)
                    kd = request.adapter.loss_from_outputs(output, target, config=request.distillation)
                    loss = (1 - alpha) * supervised + alpha * kd.loss
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite regression training loss")
                loss.backward()
                optimizer.step()
            metric = self.evaluate(model, val_loader, request.config)
            history.append(metric.primary_value)
            if compare_candidates({"metric": metric.as_dict()}, {"metric": best.as_dict()}):
                best, best_state, best_epoch = metric, copy.deepcopy(model.state_dict()), epoch
        directory = Path(request.directory)
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "best.pth"
        torch.save({"model": best_state, "parameters": parameters,
                    "output_signature": self.output_signature(request.config),
                    "initial_checkpoint": request.initial_checkpoint,
                    "teacher_checkpoint": request.teacher_checkpoint,
                    "protocol_hash": request.config.get("protocol_hash"),
                    "adapter": request.adapter.identity() if request.adapter else None,
                    "distillation": request.distillation}, checkpoint)
        details = {"best_epoch": best_epoch, "epochs_run": request.epochs,
                   "validation_history": history, "seed": request.seed}
        (directory / "training.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
        return TrainingResult(best, str(checkpoint), parameters, details)

    def smoke_test(self, args):
        checks = self.preflight(args.resolved_config)
        if not all(checks.values()):
            raise ValueError(f"Regression preflight failed: {checks}")

    def run(self, args):
        from engine.task_runtime import run_task_round
        if args.mode == "smoke":
            self.smoke_test(args)
            return {"status": "smoke_ok"}
        return run_task_round(self, args)


register_task(RegressionTask())
