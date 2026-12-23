"""Four-space strategy components owned by the detection task.

Registered into the shared registries so detection challenger manifests pass
the four-space catalogue validation in ``engine/proposer.py``. Detection v1
has no trainable PEFT beyond full fine-tuning and no stochastic batch mixing;
the augmentation component owns the (fixed) training transform and the loss
component contributes the drop-path search dimension.
"""

from optuna.distributions import FloatDistribution

from strategies.components import (
    AugmentationStrategy,
    LossRegularizationStrategy,
    register_augmentation,
    register_loss_regularization,
)


@register_augmentation("ssdd_det")
class SSDDDetectionAugmentation(AugmentationStrategy):
    """Detection augmentation: geometry transforms live in the dataset.

    The dataset adapter applies ToTensor and the deterministic
    ``Resize(1024, keep_ratio) -> Pad(1024)`` pipeline (identical for train
    and test; no LSJ, no flip), so this component contributes no search
    space and builds no batch mixer. The stochastic LSJ variant is the
    separately named ``ssdd_det_lsj`` component.
    """

    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def build_train_transform(cls, args, mean, std):
        from tasks.detection.data import DetectionTransform
        return DetectionTransform(
            pad_size=int(getattr(args, "det_max_size", 1024)))

    @classmethod
    def build_batch_mixer(cls, args):
        return None  # no Mixup/CutMix for detection v1

    @classmethod
    def validate_args(cls, args):
        if int(getattr(args, "nb_classes", 0)) < 2:
            raise ValueError(
                "Detection requires dataset.num_classes >= 2 "
                "(background + at least one class)")


@register_augmentation("ssdd_det_lsj")
class SSDDDetectionLSJAugmentation(AugmentationStrategy):
    """LSJ (large-scale-jitter) stochastic training transform for SSDD.

    Mirrors the MMDetection reference train pipeline (RandomFlip 0.5 ->
    RandomResize ratio 0.1-2.0 keep-ratio -> RandomCrop 1024 absolute_range
    allow_negative_crop -> FilterAnnotations min_gt_bbox_wh 0.01 -> Pad 114)
    via ``tasks.detection.data.DetectionLSJTransform``. Evaluation keeps the
    deterministic keep-ratio resize. Search space is empty.
    """

    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def build_train_transform(cls, args, mean, std):
        from tasks.detection.data import DetectionLSJTransform
        return DetectionLSJTransform(
            pad_size=int(getattr(args, "det_max_size", 1024)))

    @classmethod
    def build_batch_mixer(cls, args):
        return None  # no Mixup/CutMix for detection v1

    @classmethod
    def validate_args(cls, args):
        if int(getattr(args, "nb_classes", 0)) < 2:
            raise ValueError(
                "Detection requires dataset.num_classes >= 2 "
                "(background + at least one class)")


@register_loss_regularization("standard_detection")
class DetectionLossRegularizationStrategy(LossRegularizationStrategy):
    """Detection owns its loss dict; the strategy adds the drop-path dim.

    ``build_supervised_loss`` is never invoked on the detection path — the
    detector computes its own loss dictionary inside the forward pass.
    """

    @classmethod
    def get_search_space(cls):
        return {"drop_path": FloatDistribution(0.0, 0.3)}

    @classmethod
    def build_supervised_loss(cls, args, mixup_active=False):
        raise NotImplementedError(
            "The detector computes its own loss dict; supervised loss is "
            "not used on the detection path")
