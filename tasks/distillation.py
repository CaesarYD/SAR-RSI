"""Task-owned alignment and knowledge losses, independent of the outer loop."""
from dataclasses import asdict, dataclass, field
import hashlib
import inspect
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def implementation_identity(cls):
    paths = {Path(inspect.getfile(cls)).resolve(), Path(__file__).resolve()}
    for base in cls.__mro__[1:]:
        if base.__module__ != "builtins":
            paths.add(Path(inspect.getfile(base)).resolve())
    for path in getattr(cls, "contract_files", ()):
        paths.add(Path(path).resolve())
    root = Path(__file__).resolve().parents[1]
    def key(path):
        return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    return {key(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


@dataclass(frozen=True)
class CompatibilityReport:
    supported: bool
    adapter: str
    reasons: tuple[str, ...] = ()
    alignment: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


@dataclass
class LossReport:
    loss: torch.Tensor
    valid_units: int
    normalization: str
    terms: dict = field(default_factory=dict)


@dataclass
class TransferBatch:
    teacher_inputs: object
    student_inputs: object
    targets: object = None
    valid_mask: torch.Tensor | None = None
    alignment: dict = field(default_factory=dict)


class OutputDistillationAdapter:
    id = "output"
    version = 1
    semantic_fields = ()
    contract_files = ()

    def identity(self):
        return {"id": self.id, "version": self.version,
                "implementation": implementation_identity(type(self)),
                "normalization": "mean_over_valid_units",
                "projection": "none", "sample_selection": "all_valid"}

    def check_pair(self, teacher, student, protocol=None):
        reasons = []
        for key in self.semantic_fields:
            if key not in teacher or key not in student:
                reasons.append(f"missing_{key}")
            elif teacher[key] != student[key]:
                reasons.append(f"incompatible_{key}")
        return CompatibilityReport(not reasons, self.id, tuple(reasons),
                                   {key: teacher.get(key) for key in self.semantic_fields})

    def build_batch(self, batch, teacher=None, student=None):
        if isinstance(batch, TransferBatch):
            return batch
        if isinstance(batch, dict):
            return TransferBatch(**batch)
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            raise ValueError("Multi-view batches must explicitly use TransferBatch")
        inputs, targets = batch[:2]
        return TransferBatch(inputs, inputs, targets)

    def compute_loss(self, teacher, student, batch, config):
        batch = self.build_batch(batch)
        with torch.no_grad():
            teacher_output = teacher(batch.teacher_inputs)
        student_output = student(batch.student_inputs)
        return self.loss_from_outputs(
            student_output, teacher_output, batch.valid_mask, config, batch.alignment)

    def measure_transfer_evidence(self, teacher, student, loader):
        # Missing task evidence is explicitly unavailable, never a passing zero.
        return {"available": False, "reason": "no_task_specific_transfer_measure"}


def _reduce(values, mask, normalization):
    if mask is None:
        mask = torch.ones_like(values, dtype=torch.bool)
    if mask.shape != values.shape or mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean and match supervision units")
    valid = int(mask.sum().item())
    # Empty batches retain a zero gradient without introducing NaN or division by zero.
    loss = values[mask].mean() if valid else values[mask].sum()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite distillation loss")
    return LossReport(loss, valid, normalization, {"knowledge": loss})


class ClassificationDistillationAdapter(OutputDistillationAdapter):
    id = "classification_soft_kl"
    semantic_fields = ("labels",)

    def loss_from_outputs(self, student, teacher, valid_mask=None, config=None, alignment=None):
        if student.ndim != 2 or teacher.shape != student.shape:
            raise ValueError("Classification distillation requires aligned [N, C] logits")
        temperature = float((config or {}).get("temperature", 3.0))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        terms = F.kl_div(F.log_softmax(student / temperature, -1),
                         F.softmax(teacher.detach() / temperature, -1),
                         reduction="none").sum(-1) * temperature ** 2
        return _reduce(terms, valid_mask, "mean_over_valid_samples")


class RegressionDistillationAdapter(OutputDistillationAdapter):
    id = "regression_output_mse"
    semantic_fields = ("outputs", "unit")

    def loss_from_outputs(self, student, teacher, valid_mask=None, config=None, alignment=None):
        if student.shape != teacher.shape or student.ndim != 2:
            raise ValueError("Regression distillation requires aligned [N, D] outputs")
        terms = (student - teacher.detach()).square().mean(-1)
        return _reduce(terms, valid_mask, "mean_over_samples_and_outputs")


class SegmentationDistillationAdapter(OutputDistillationAdapter):
    """Pixel KL for an explicitly shared grid; unequal crops must be mapped first."""
    id = "segmentation_pixel_kl"
    semantic_fields = ("labels", "spatial_frame")

    def loss_from_outputs(self, student, teacher, valid_mask=None, config=None, alignment=None):
        if not (alignment or {}).get("shared_grid", False):
            raise ValueError("Segmentation requires explicit shared_grid alignment")
        if student.ndim != 4 or teacher.shape != student.shape:
            raise ValueError("Segmentation requires aligned [N, C, H, W] logits")
        if valid_mask is None:
            raise ValueError("Segmentation requires an explicit valid-pixel mask")
        flattened_student = student.permute(0, 2, 3, 1).reshape(-1, student.shape[1])
        flattened_teacher = teacher.permute(0, 2, 3, 1).reshape(-1, teacher.shape[1])
        if valid_mask.shape != (student.shape[0], *student.shape[2:]):
            raise ValueError("Pixel mask shape does not match logits")
        result = ClassificationDistillationAdapter().loss_from_outputs(
            flattened_student, flattened_teacher, valid_mask.reshape(-1), config)
        result.normalization = "mean_over_valid_pixels"
        return result


def decide_distillation(compatibility, policy, recommendation="defer", evidence=None,
                        rounds_used=0):
    """Compatibility and resource limits precede optional evidence-based admission."""
    mode = policy.get("mode", "auto")
    if mode not in {"always", "auto", "never"}:
        raise ValueError("Unknown collaboration mode")
    result = {"admitted": False, "compatibility": compatibility.as_dict(),
              "evidence": evidence or {"available": False}, "user_mode": mode}
    if mode == "never":
        return {**result, "decision": "user_disabled"}
    if not compatibility.supported:
        if mode == "always" and policy.get("on_incompatible", "error") == "error":
            raise ValueError(f"Required distillation is incompatible: {compatibility.reasons}")
        return {**result, "decision": "incompatible"}
    if rounds_used >= int(policy.get("max_collaboration_rounds", 0)):
        return {**result, "decision": "collaboration_budget_exhausted"}
    if int(policy.get("training_epochs", 0)) <= 0:
        return {**result, "decision": "zero_training_budget"}
    if mode == "always":
        return {**result, "admitted": True, "decision": "unconditional_distillation"}
    if recommendation == "skip":
        return {**result, "decision": "strategy_declined"}
    if not evidence or not evidence.get("available"):
        return {**result, "decision": "evidence_unavailable"}
    admitted = evidence.get("admitted") is True
    return {**result, "admitted": admitted,
            "decision": "task_evidence_passed" if admitted else "task_evidence_rejected"}
