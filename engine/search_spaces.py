import copy
import optuna
from optuna.distributions import (
    FloatDistribution,
    IntDistribution,
    CategoricalDistribution,
)

SHARED_SEARCH_SPACE = {
    "blr": FloatDistribution(1e-4, 1e-1, log=True),
    "weight_decay": FloatDistribution(1e-5, 0.1, log=True),
    "warmup_epochs": IntDistribution(0, 10),
    "layer_decay": FloatDistribution(0.5, 1.0),
    "drop_path": FloatDistribution(0.0, 0.3),
    "smoothing": FloatDistribution(0.0, 0.2),
    "mixup": FloatDistribution(0.0, 0.5),
    "cutmix": FloatDistribution(0.0, 0.5),
    # Focal loss gamma (0 = disabled, uses mixup/smoothing path instead)
    "focal_loss_gamma": CategoricalDistribution([0.0, 0.5, 1.0, 2.0]),
}


def compose_search_space(method_cls, args=None):
    if args is None:
        shared = method_cls.get_shared_search_space()
        return {**shared, **method_cls.get_search_space()}

    explicit = getattr(args, "strategy_search_space", None)
    if explicit is not None:
        # A v2 manifest is an allow-list. An explicit empty mapping means a
        # fully fixed strategy; absence of the attribute preserves legacy
        # component-default behavior.
        return dict(explicit)

    import util.datasets_for_tune  # noqa: F401
    from strategies.components import (
        AUGMENTATION_TO_CLASS, LOSS_REGULARIZATION_TO_CLASS,
        OPTIMIZATION_TO_CLASS, compose_component_search_space)
    augmentation = AUGMENTATION_TO_CLASS[
        getattr(args, "augmentation_strategy", "standard_sar")]
    optimization = OPTIMIZATION_TO_CLASS[
        getattr(args, "optimization_strategy", "standard_optimizer_cosine")]
    objective = LOSS_REGULARIZATION_TO_CLASS[
        getattr(args, "loss_regularization_strategy", "standard_classification")]
    merged = compose_component_search_space(
        method_cls, augmentation, optimization, objective)
    # Exclude pinned params (from manifest or CLI-specified defaults)
    fixed = set(getattr(args, "fixed_strategy_params", ()))
    # When user pins focal=0, remove it from search to avoid mass pruning
    if float(getattr(args, "focal_loss_gamma", 0.0) or 0.0) == 0.0:
        fixed.add("focal_loss_gamma")
    if fixed:
        merged = {k: v for k, v in merged.items() if k not in fixed}
    return merged


def trial_params_to_namespace(trial, search_space, base_args):
    args = copy.deepcopy(base_args)
    for name, distribution in search_space.items():
        value = trial._suggest(name, distribution)
        setattr(args, name, value)

    # Convert num_unfreeze_layers (int) to unfreeze_layers (list) for methods that need it
    n = getattr(args, 'num_unfreeze_layers', None)
    if n is not None:
        num_blocks = len(getattr(args, 'unfreeze_layers', list(range(12))))
        setattr(args, 'unfreeze_layers', list(range(num_blocks - n, num_blocks)))
        delattr(args, 'num_unfreeze_layers')

    return args
