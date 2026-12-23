"""The four reusable challenger spaces: PEFT, augmentation, optimization and loss."""

from .components import (
    AUGMENTATION_TO_CLASS,
    LOSS_REGULARIZATION_TO_CLASS,
    METHOD_TO_CLASS,
    OPTIMIZATION_TO_CLASS,
    AugmentationStrategy,
    LossRegularizationStrategy,
    OptimizationStrategy,
    TuningMethod,
    register_augmentation,
    register_loss_regularization,
    register_optimization,
    register_tuning_method,
)

__all__ = [
    "METHOD_TO_CLASS", "TuningMethod", "register_tuning_method",
    "AUGMENTATION_TO_CLASS", "OPTIMIZATION_TO_CLASS",
    "LOSS_REGULARIZATION_TO_CLASS", "AugmentationStrategy",
    "OptimizationStrategy", "LossRegularizationStrategy",
    "register_augmentation", "register_optimization",
    "register_loss_regularization",
]
