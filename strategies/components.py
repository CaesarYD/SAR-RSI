"""Composable extension points for agent-designed fine-tuning strategies.

The four reusable challenger spaces live in this one module:

- PEFT: ``TuningMethod`` base class, ``METHOD_TO_CLASS`` registry, and the
  built-in ``vpt`` / ``full`` / ``hivit_last_n`` methods;
- augmentation: ``AugmentationStrategy``;
- optimization: ``OptimizationStrategy``;
- loss/regularization: ``LossRegularizationStrategy``.

Each space has a registration decorator, and the factory functions at the
bottom assemble and validate a complete four-space strategy.
"""

import copy
import math
from dataclasses import dataclass, field
from typing import Mapping

import torch
from timm.data.mixup import Mixup
import torch.nn as nn
import torch.nn.functional as F
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy


AUGMENTATION_TO_CLASS = {}
OPTIMIZATION_TO_CLASS = {}
LOSS_REGULARIZATION_TO_CLASS = {}


def _register(registry, name, cls, base_cls):
    if not name or not isinstance(name, str):
        raise ValueError("A strategy component needs a non-empty string name")
    if not issubclass(cls, base_cls):
        raise TypeError(f"{cls.__name__} must inherit {base_cls.__name__}")
    if name in registry and registry[name] is not cls:
        raise ValueError(f"Strategy component {name!r} is already registered")
    registry[name] = cls
    cls.component_name = name
    return cls


def register_augmentation(name):
    return lambda cls: _register(AUGMENTATION_TO_CLASS, name, cls, AugmentationStrategy)


def register_optimization(name):
    return lambda cls: _register(OPTIMIZATION_TO_CLASS, name, cls, OptimizationStrategy)


def register_loss_regularization(name):
    return lambda cls: _register(
        LOSS_REGULARIZATION_TO_CLASS, name, cls, LossRegularizationStrategy)


class StrategyComponent:
    """Common contract shared by all non-PEFT strategy components."""

    component_name = None

    @classmethod
    def get_search_space(cls):
        """Return Optuna distributions owned by this component."""
        return {}

    @classmethod
    def validate_args(cls, args):
        """Raise ``ValueError`` when the merged strategy is incompatible."""


class AugmentationStrategy(StrategyComponent):
    """Build a complete training transform for one candidate.

    Implementations receive the merged argparse namespace and normalization
    statistics. Evaluation transforms intentionally remain fixed.
    """

    @classmethod
    def build_train_transform(cls, args, mean, std):
        raise NotImplementedError

    @classmethod
    def build_batch_mixer(cls, args):
        active = (getattr(args, "mixup", 0.0) > 0
                  or getattr(args, "cutmix", 0.0) > 0
                  or getattr(args, "cutmix_minmax", None) is not None)
        if not active:
            return None
        return Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix,
            cutmix_minmax=args.cutmix_minmax, prob=args.mixup_prob,
            switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)


class OptimizationStrategy(StrategyComponent):
    """Construct an optimizer and own its learning-rate schedule."""

    @classmethod
    def build_optimizer(cls, param_groups, args, lr):
        raise NotImplementedError

    @classmethod
    def adjust_learning_rate(cls, optimizer, epoch, args):
        raise NotImplementedError


class LossRegularizationStrategy(StrategyComponent):
    """Construct supervised loss and optionally add model regularization."""

    @classmethod
    def build_supervised_loss(cls, args, mixup_active=False):
        raise NotImplementedError

    @classmethod
    def regularization_loss(cls, model, logits, targets, args):
        return logits.new_zeros(())

    @classmethod
    def reweight_loss_dict(cls, loss_dict, args):
        """Task hook: adjust a task-owned loss dict before summation.

        Detection computes its loss dict inside the model forward; a loss
        strategy may reweight terms (e.g. box regression) here. The default
        is a no-op so classification and stock detection are unaffected.
        """
        return loss_dict

    @classmethod
    def build_criterion(cls, args, model=None, mixup_active=False):
        supervised = cls.build_supervised_loss(args, mixup_active=mixup_active)
        return CompositeCriterion(supervised, cls, model, args)


class CompositeCriterion(nn.Module):
    """Add a component's differentiable regularizer to its supervised loss."""

    def __init__(self, supervised, component_cls, model, args):
        super().__init__()
        self.supervised = supervised
        self.component_cls = component_cls
        self.model = model
        self.args = args

    def forward(self, logits, targets):
        loss = self.supervised(logits, targets)
        if self.model is None:
            return loss
        return loss + self.component_cls.regularization_loss(
            self.model, logits, targets, self.args)


@register_optimization("standard_optimizer_cosine")
class StandardOptimizationStrategy(OptimizationStrategy):
    """Existing AdamW/SGD/RAdam choice with warmup and cosine/SGDR schedule."""

    @classmethod
    def get_search_space(cls):
        from optuna.distributions import (
            CategoricalDistribution, FloatDistribution, IntDistribution)
        return {
            "optimizer": CategoricalDistribution(["adamw", "sgd", "radam"]),
            "blr": FloatDistribution(1e-4, 1e-1, log=True),
            "weight_decay": FloatDistribution(1e-5, 0.1, log=True),
            "warmup_epochs": IntDistribution(0, 10),
            "layer_decay": FloatDistribution(0.5, 1.0),
            "clip_grad": FloatDistribution(0.1, 5.0, log=True),
        }

    @classmethod
    def build_optimizer(cls, param_groups, args, lr):
        name = getattr(args, "optimizer", "adamw")
        betas = (
            float(getattr(args, "adam_beta1", 0.9)),
            float(getattr(args, "adam_beta2", 0.999)),
        )
        if name == "sgd":
            return torch.optim.SGD(param_groups, lr=lr, momentum=0.9)
        if name == "radam":
            return torch.optim.RAdam(
                param_groups, lr=lr, betas=betas,
                weight_decay=getattr(args, "weight_decay", 5e-4))
        if name != "adamw":
            raise ValueError(f"Unsupported optimizer for {cls.component_name}: {name}")
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas)

    @classmethod
    def adjust_learning_rate(cls, optimizer, epoch, args):
        warmup = max(0, int(getattr(args, "warmup_epochs", 0)))
        if warmup and epoch < warmup:
            if getattr(args, "warmup_type", "linear") == "constant":
                lr = float(getattr(args, "warmup_lr", 1e-5))
            else:
                lr = args.lr * epoch / warmup
        elif getattr(args, "cosine_restarts", False):
            t_cur = epoch - warmup
            period = max(1, int(getattr(args, "restart_period", 50)))
            multiplier = max(1.0, float(getattr(args, "restart_mult", 2.0)))
            while t_cur >= period:
                t_cur -= period
                period = max(1, int(period * multiplier))
            lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (
                1.0 + math.cos(math.pi * t_cur / period))
        else:
            duration = max(float(getattr(args, "epochs", 1)) - warmup, 1.0)
            progress = max(0.0, epoch - warmup) / duration
            lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (
                1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        return lr


@register_optimization("standard_optimizer_multistep")
class StandardOptimizerMultistep(OptimizationStrategy):
    """AdamW/SGD/RAdam with epoch-based warmup + MultiStepLR.

    Mirrors the reference ViTDet schedule (warmup then MultiStepLR stepping
    the LR by ``multistep_gamma`` at ``multistep_milestones``), epoch-based so
    the engine's epoch loop applies it directly. The reference 100ep COCO
    schedule drops at 88.9%/96.3% of training; convert milestones to this
    profile's epoch count by the same fractions (e.g. 36 epochs -> [32, 35]).
    """

    @classmethod
    def get_search_space(cls):
        from optuna.distributions import (
            CategoricalDistribution, FloatDistribution, IntDistribution)
        return {
            "optimizer": CategoricalDistribution(["adamw", "sgd", "radam"]),
            "blr": FloatDistribution(1e-5, 1e-3, log=True),
            "weight_decay": FloatDistribution(1e-5, 0.1, log=True),
            "warmup_epochs": IntDistribution(0, 3),
            "layer_decay": FloatDistribution(0.5, 1.0),
            "clip_grad": FloatDistribution(0.1, 5.0, log=True),
        }

    @classmethod
    def build_optimizer(cls, param_groups, args, lr):
        name = getattr(args, "optimizer", "adamw")
        betas = (
            float(getattr(args, "adam_beta1", 0.9)),
            float(getattr(args, "adam_beta2", 0.999)),
        )
        if name == "sgd":
            return torch.optim.SGD(param_groups, lr=lr, momentum=0.9)
        if name == "radam":
            return torch.optim.RAdam(
                param_groups, lr=lr, betas=betas,
                weight_decay=getattr(args, "weight_decay", 5e-4))
        if name != "adamw":
            raise ValueError(f"Unsupported optimizer for {cls.component_name}: {name}")
        return torch.optim.AdamW(param_groups, lr=lr, betas=betas)

    @classmethod
    def adjust_learning_rate(cls, optimizer, epoch, args):
        warmup = max(0, int(getattr(args, "warmup_epochs", 0)))
        if warmup and epoch < warmup:
            if getattr(args, "warmup_type", "linear") == "constant":
                lr = float(getattr(args, "warmup_lr", 1e-5))
            else:
                lr = args.lr * epoch / warmup
        else:
            milestones = sorted(
                int(m) for m in getattr(args, "multistep_milestones", ()))
            gamma = float(getattr(args, "multistep_gamma", 0.1))
            scale = gamma ** sum(1 for m in milestones if epoch >= m)
            lr = args.lr * scale
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        return lr


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        return (ce * (1.0 - pt) ** self.gamma).mean()


@register_loss_regularization("standard_classification")
class StandardLossRegularizationStrategy(LossRegularizationStrategy):
    """Existing soft-target, smoothing, focal, or cross-entropy behavior."""

    @classmethod
    def get_search_space(cls):
        from optuna.distributions import CategoricalDistribution, FloatDistribution
        return {
            "drop_path": FloatDistribution(0.0, 0.3),
            "smoothing": FloatDistribution(0.0, 0.2),
            "focal_loss_gamma": CategoricalDistribution([0.0, 0.5, 1.0, 2.0]),
        }

    @classmethod
    def validate_args(cls, args):
        focal = float(getattr(args, "focal_loss_gamma", 0.0) or 0.0)
        mixup = float(getattr(args, "mixup", 0.0) or 0.0)
        cutmix = float(getattr(args, "cutmix", 0.0) or 0.0)
        if focal > 0 and (mixup > 0 or cutmix > 0):
            raise ValueError("Focal loss cannot consume Mixup/CutMix soft targets")

    @classmethod
    def build_supervised_loss(cls, args, mixup_active=False):
        cls.validate_args(args)
        if mixup_active:
            return SoftTargetCrossEntropy()
        gamma = float(getattr(args, "focal_loss_gamma", 0.0) or 0.0)
        if gamma > 0:
            return FocalLoss(gamma=gamma)
        smoothing = float(getattr(args, "smoothing", 0.0) or 0.0)
        if smoothing > 0:
            return LabelSmoothingCrossEntropy(smoothing=smoothing)
        return nn.CrossEntropyLoss()


@dataclass(frozen=True)
class CompositeFineTuningStrategy:
    """One executable strategy assembled from exactly four subspaces."""

    name: str
    peft_method: str
    augmentation: str
    optimization: str
    loss_regularization: str
    parameters: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    hypotheses: Mapping[str, str] = field(default_factory=dict)

    def validate(self):
        import util.datasets_for_tune  # noqa: F401
        discover_strategy_plugins()
        registries = {
            "peft": METHOD_TO_CLASS,
            "augmentation": AUGMENTATION_TO_CLASS,
            "optimization": OPTIMIZATION_TO_CLASS,
            "loss_regularization": LOSS_REGULARIZATION_TO_CLASS,
        }
        names = {
            "peft": self.peft_method,
            "augmentation": self.augmentation,
            "optimization": self.optimization,
            "loss_regularization": self.loss_regularization,
        }
        for space, component_name in names.items():
            if component_name not in registries[space]:
                raise ValueError(
                    f"Unknown {space} component {component_name!r}; the agent must "
                    "implement and register it before composing the strategy")
        unknown_spaces = set(self.parameters) - set(registries)
        if unknown_spaces:
            raise ValueError(f"Unknown parameter subspaces: {sorted(unknown_spaces)}")
        return self

    def merged_args(self, base_args):
        """Apply component parameters while rejecting cross-space collisions."""
        self.validate()
        args = copy.deepcopy(base_args)
        args.finetune_method = self.peft_method
        args.augmentation_strategy = self.augmentation
        args.optimization_strategy = self.optimization
        args.loss_regularization_strategy = self.loss_regularization
        owners = {}
        fixed = []
        for space in ("peft", "augmentation", "optimization", "loss_regularization"):
            for key, value in dict(self.parameters.get(space, {})).items():
                if key in owners and getattr(args, key, value) != value:
                    raise ValueError(
                        f"Parameter {key!r} conflicts between {owners[key]} and {space}")
                owners[key] = space
                setattr(args, key, value)
                fixed.append(key)
        args.fixed_strategy_params = tuple(sorted(set(fixed)))
        args.strategy_name = self.name
        return args


def discover_strategy_plugins(package_name="strategy_plugins.generated", plugin_files=None):
    """Import strategy plugins, honoring the workflow's explicit allowlist.

    Legacy runs without an allowlist retain package-wide discovery. New
    TaskSpec runs set ``AUTORESEARCH_PLUGIN_ALLOWLIST`` and therefore execute
    only files archived for the current experiment.
    """
    import hashlib
    import importlib
    import importlib.util
    import json
    import os
    import pkgutil
    if plugin_files is None:
        encoded = os.environ.get("AUTORESEARCH_PLUGIN_ALLOWLIST")
        if encoded:
            plugin_files = json.loads(encoded)
    if plugin_files is not None:
        loaded = []
        for value in plugin_files:
            path = os.path.abspath(str(value))
            if not os.path.isfile(path) or not path.endswith(".py"):
                raise FileNotFoundError(f"Allowlisted strategy plugin missing: {path}")
            name = "autoresearch_plugin_" + hashlib.sha256(
                path.encode("utf-8")).hexdigest()[:16]
            if name not in __import__("sys").modules:
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                __import__("sys").modules[name] = module
                spec.loader.exec_module(module)
            loaded.append(path)
        return loaded
    try:
        package = importlib.import_module(package_name)
    except ModuleNotFoundError:
        return []
    loaded = []
    for module in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        importlib.import_module(module.name)
        loaded.append(module.name)
    return loaded

def get_augmentation_strategy(args):
    name = getattr(args, "augmentation_strategy", "standard_sar")
    if name not in AUGMENTATION_TO_CLASS:
        discover_strategy_plugins()
    if name not in AUGMENTATION_TO_CLASS:
        raise ValueError(f"Unknown augmentation strategy: {name}")
    return AUGMENTATION_TO_CLASS[name]


def get_optimization_strategy(args):
    name = getattr(args, "optimization_strategy", "standard_optimizer_cosine")
    if name not in OPTIMIZATION_TO_CLASS:
        discover_strategy_plugins()
    if name not in OPTIMIZATION_TO_CLASS:
        raise ValueError(f"Unknown optimization strategy: {name}")
    return OPTIMIZATION_TO_CLASS[name]


def get_loss_regularization_strategy(args):
    name = getattr(args, "loss_regularization_strategy", "standard_classification")
    if name not in LOSS_REGULARIZATION_TO_CLASS:
        discover_strategy_plugins()
    if name not in LOSS_REGULARIZATION_TO_CLASS:
        raise ValueError(f"Unknown loss/regularization strategy: {name}")
    return LOSS_REGULARIZATION_TO_CLASS[name]


def build_optimizer(param_groups, args, lr):
    component = get_optimization_strategy(args)
    component.validate_args(args)
    return component.build_optimizer(param_groups, args, lr)


def build_batch_mixer(args):
    component = get_augmentation_strategy(args)
    component.validate_args(args)
    return component.build_batch_mixer(args)




def build_criterion(args, model=None, mixup_active=False):
    component = get_loss_regularization_strategy(args)
    component.validate_args(args)
    return component.build_criterion(args, model=model, mixup_active=mixup_active)


def compose_component_search_space(peft_cls, augmentation_cls,
                                   optimization_cls, loss_regularization_cls):
    """Merge four Optuna spaces and reject ambiguous parameter ownership."""
    spaces = {
        "peft": peft_cls.get_search_space(),
        "augmentation": augmentation_cls.get_search_space(),
        "optimization": optimization_cls.get_search_space(),
        "loss_regularization": loss_regularization_cls.get_search_space(),
    }
    merged = {}
    owners = {}
    for space, values in spaces.items():
        for key, distribution in values.items():
            if key in merged:
                raise ValueError(
                    f"Search-space parameter {key!r} is owned by both {owners[key]} and {space}")
            merged[key] = distribution
            owners[key] = space
    return merged


# ---------------------------------------------------------------------------
# PEFT space: TuningMethod base class, registry, and built-in methods.
# (Consolidated from the former strategies/peft.py; agent-authored methods
# register through ``register_tuning_method``.)
# ---------------------------------------------------------------------------


class TuningMethod:
    """Fine-tuning method base class: model freezing and checkpoint loading."""

    # Legacy methods were authored against flat ViT blocks. Agent-authored
    # HiViT strategies must opt in explicitly after inspecting capabilities.
    supported_model_families = ("vit",)

    def __init__(self, model: nn.Module, args):
        self.model = model
        self.args = args

    @classmethod
    def get_search_space(cls) -> dict:
        """Override in subclasses to define method-specific Optuna search space."""
        return {}

    @classmethod
    def get_shared_search_space(cls) -> dict:
        from engine.search_spaces import SHARED_SEARCH_SPACE
        return SHARED_SEARCH_SPACE

    @staticmethod
    def freeze_model(model: nn.Module):
        for param in model.parameters():
            param.requires_grad = False

    @staticmethod
    def unfreeze_model(model: nn.Module):
        for param in model.parameters():
            param.requires_grad = True

    def load_checkpoint(self):
        """Load and validate a family-specific pretraining checkpoint."""
        from models.registry import load_pretrained_checkpoint

        print(f"Load pre-trained checkpoint from: {self.args.finetune}")
        msg = load_pretrained_checkpoint(self.model, self.args)
        print(msg)

    def configure(self):
        """Subclasses must return the configured model with trainable scope set."""
        raise NotImplementedError

    def apply(self):
        """Load pretrained weights, then run the subclass configure step."""
        self.load_checkpoint()
        return self.configure()


METHOD_TO_CLASS = {}


def register_tuning_method(name):
    """Register an agent-authored PEFT implementation.

    Agent-generated plugins should decorate a TuningMethod subclass with this
    function.
    """
    def decorator(cls):
        if not issubclass(cls, TuningMethod):
            raise TypeError(f"{cls.__name__} must inherit TuningMethod")
        if name in METHOD_TO_CLASS and METHOD_TO_CLASS[name] is not cls:
            raise ValueError(f"Tuning method {name!r} is already registered")
        METHOD_TO_CLASS[name] = cls
        return cls
    return decorator


@register_tuning_method("vpt")
class VPTTuning(TuningMethod):
    """Shallow Visual Prompt Tuning: learnable prefix tokens before blocks."""

    @classmethod
    def get_search_space(cls):
        from optuna.distributions import (
            CategoricalDistribution, FloatDistribution, IntDistribution,
        )
        return {
            "vpt_num_tokens": CategoricalDistribution([1, 4, 8, 16, 32]),
            "vpt_dropout": FloatDistribution(0.0, 0.3),
        }

    def configure(self):
        self.freeze_model(self.model)
        num_tokens = int(getattr(self.args, "vpt_num_tokens", 8))
        embed_dim = int(self.model.embed_dim)
        self.model.vpt_prompts = torch.nn.Parameter(
            torch.zeros(1, num_tokens, embed_dim))
        torch.nn.init.normal_(self.model.vpt_prompts, std=0.02)

        # Replace forward_features with a VPT-aware version.
        _orig_forward_features = self.model.forward_features

        def vpt_forward_features(x):
            B = x.shape[0]
            x = self.model.patch_embed(x)
            cls_tokens = self.model.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)  # (B, 1+196, 768)
            x = x + self.model.pos_embed
            # Prepend prompt tokens (no position embedding)
            prompts = self.model.vpt_prompts.expand(B, -1, -1)
            x = torch.cat((prompts, x), dim=1)  # (B, P+1+196, 768)
            x = self.model.pos_drop(x)
            for blk in self.model.blocks:
                x = blk(x)
            # cls token is now at index P (after prompts)
            return self.model.norm(x[:, num_tokens])

        self.model.forward_features = vpt_forward_features

        for p in self.model.head.parameters():
            p.requires_grad = True

        # VPT prompts and head are the only trainable params. The project's
        # calling code treats the return value as the model.
        return self.model


@register_tuning_method("full")
class FullFineTuning(TuningMethod):
    """Standard full fine-tuning: all parameters trainable."""

    supported_model_families = ("vit", "hivit")

    @classmethod
    def get_search_space(cls):
        return {}

    def configure(self):
        self.unfreeze_model(self.model)
        # The project's calling code treats the return value as the model.
        return self.model


@register_tuning_method("hivit_last_n")
class HiViTLastNTuning(TuningMethod):
    """SAR-RSI partial fine-tuning: final N attention blocks and head."""

    supported_model_families = ("hivit",)

    @classmethod
    def get_search_space(cls):
        # Round 0 fixes N=6. Numeric or structural variants are proposed by
        # AutoResearch as explicit later hypotheses rather than hidden here.
        return {}

    def configure(self):
        from models.registry import describe_model_capabilities

        capabilities = describe_model_capabilities(self.model)
        if capabilities["model_family"] != "hivit":
            raise ValueError("hivit_last_n requires --model hivit_base")
        count = int(getattr(self.args, "hivit_tail_blocks", 6))
        attention_indices = capabilities["attention_block_indices"]
        if count < 0 or count > len(attention_indices):
            raise ValueError(
                f"hivit_tail_blocks must be in [0, {len(attention_indices)}]")

        self.freeze_model(self.model)
        for index in attention_indices[-count:] if count else ():
            for parameter in self.model.blocks[index].parameters():
                parameter.requires_grad = True
        for parameter in self.model.fc_norm.parameters():
            parameter.requires_grad = True
        for parameter in self.model.head.parameters():
            parameter.requires_grad = True
        self.model.tuning_capabilities = capabilities
        self.model.tuned_attention_block_indices = tuple(
            attention_indices[-count:] if count else ())
        print(
            "hivit_last_n: trainable attention blocks="
            f"{self.model.tuned_attention_block_indices}, plus fc_norm/head")
        return self.model


def configure_model_for_finetuning(model: nn.Module, args):
    """Select the TuningMethod for args.finetune_method and configure the model."""
    if args.finetune_method not in METHOD_TO_CLASS:
        discover_strategy_plugins()
    if args.finetune_method not in METHOD_TO_CLASS:
        raise ValueError(f"Unsupported method: {args.finetune_method}")
    method_cls = METHOD_TO_CLASS[args.finetune_method]
    from models.registry import model_family
    family = model_family(args)
    supported = tuple(getattr(
        method_cls, "supported_model_families", ("vit",)))
    if family not in supported:
        raise ValueError(
            f"Fine-tuning method {args.finetune_method!r} supports "
            f"{supported}, not model family {family!r}. HiViT strategies "
            "must declare supported_model_families=('hivit',) and use "
            "describe_model_capabilities().")
    tuning_instance = method_cls(model, args)
    return tuning_instance.apply()
