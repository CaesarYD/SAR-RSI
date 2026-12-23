"""Detection-head extension point and manifest-level parameter ownership."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict

import torch.nn as nn

from models.vitdet import LN2d

DETECTION_HEAD_TO_CLASS = {}
DETECTION_HEAD_SEARCH_SPACES = {}


def configure_detection_head_search_space(name, schema):
    """Load profile-owned Optuna ranges without embedding experiment values."""
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    if name not in DETECTION_HEAD_TO_CLASS:
        raise ValueError(f"Unknown detection head {name!r}")
    allowed = DETECTION_HEAD_TO_CLASS[name].get_parameter_specs()
    normalized = {}
    for parameter, spec in dict(schema or {}).items():
        if parameter not in allowed:
            raise ValueError(
                f"Detection-head search parameter {parameter!r} is not consumed "
                f"by {name}")
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind == "float":
            normalized[parameter] = FloatDistribution(
                float(spec["low"]), float(spec["high"]),
                log=bool(spec.get("log", False)), step=spec.get("step"))
        elif kind == "int":
            normalized[parameter] = IntDistribution(
                int(spec["low"]), int(spec["high"]),
                log=bool(spec.get("log", False)), step=int(spec.get("step", 1)))
        elif kind == "categorical":
            normalized[parameter] = CategoricalDistribution(spec["choices"])
        else:
            raise ValueError(f"Invalid configured search distribution for {parameter!r}")
    DETECTION_HEAD_SEARCH_SPACES[name] = normalized


def register_detection_head(name):
    def decorate(cls):
        if not name or not isinstance(name, str):
            raise ValueError("Detection head needs a non-empty string name")
        if not issubclass(cls, DetectionHead):
            raise TypeError(f"{cls.__name__} must inherit DetectionHead")
        existing = DETECTION_HEAD_TO_CLASS.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(f"Detection head {name!r} is already registered")
        DETECTION_HEAD_TO_CLASS[name] = cls
        cls.component_name = name
        return cls
    return decorate


class DetectionHead(ABC):
    """One first-class detection-head strategy component.

    Detection has five strategy spaces: PEFT, augmentation, optimization,
    loss/regularization, and this task-owned detection-head space.  A head
    owns every parameter that changes its executable detector topology or
    proposal/post-processing behaviour.  The schema is deliberately separate
    from the profile's default Optuna ranges: a manifest may pin any consumed
    parameter, while the profile supplies the default ranges when it does not
    provide an explicit schema.
    """

    component_name = None
    supported_task_plugins = ("object_detection",)
    # Architecture is selected outside Optuna.  A head's numeric search space
    # is conditional on this value; mixing unrelated model families inside one
    # trial would leave most parameters inactive and make trials incomparable.
    architecture_family = "unknown"
    supports_instance_masks = False

    @classmethod
    def get_search_space(cls):
        return {}

    @classmethod
    def get_parameter_specs(cls):
        """Return manifest-safe schemas for all parameters this head consumes."""
        return {}

    @classmethod
    def required_parameters(cls):
        """Return parameters every challenger manifest must pin or tune."""
        return ()

    @classmethod
    @abstractmethod
    def build_model(cls, args):
        """Return a detector compatible with the resolved task config."""

    @classmethod
    def supports_distillation_with(cls, other_head: str) -> bool:
        return cls.component_name == other_head


@register_detection_head("fasterrcnn_standard")
class FasterRCNNStandardHead(DetectionHead):
    """Torchvision Faster R-CNN head family for the first detection adapter."""

    architecture_family = "two_stage"

    @classmethod
    def get_search_space(cls):
        return dict(DETECTION_HEAD_SEARCH_SPACES.get(cls.component_name, {}))

    @classmethod
    def get_parameter_specs(cls):
        return {
            "head_box_score_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_detections_per_img": {"type": "int", "low": 1, "high": 1000},
        }

    @classmethod
    def required_parameters(cls):
        return ("head_box_score_thresh", "head_detections_per_img")

    @classmethod
    def build_model(cls, args):
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        num_classes = int(getattr(args, "nb_classes", 0))
        if num_classes < 2:
            raise ValueError(
                "Detection num_classes includes background and must be >= 2")
        parameters = getattr(args, "detection_head_params", None)
        if not isinstance(parameters, dict):
            raise ValueError(
                "Detection-head parameters must be defined in task.detection_head.parameters")
        required = {"head_box_score_thresh", "head_detections_per_img"}
        missing = sorted(required.difference(parameters))
        if missing:
            raise ValueError(
                f"Detection-head config is missing required parameters: {missing}")
        return fasterrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=num_classes,
            box_score_thresh=float(parameters["head_box_score_thresh"]),
            box_detections_per_img=int(parameters["head_detections_per_img"]),
        )


class _VitDetBackbone(nn.Module):
    """ViTDet ViT + SimpleFPN wrapped for torchvision FasterRCNN.

    torchvision expects a backbone that returns an ``OrderedDict`` of feature
    maps and exposes ``out_channels``; SimpleFPN produces the 4..64 stride
    pyramid from the backbone's single stride-16 map.
    """

    def __init__(self, args):
        super().__init__()
        from models.vitdet import SimpleFPN, ViT, load_vitdet_checkpoint

        img_size = int(getattr(args, "det_min_size", 640))
        patch_size = int(getattr(args, "det_patch_size", 16))
        window_size = int(getattr(args, "det_window_size", 14))
        drop_path = float(getattr(args, "drop_path", 0.1))
        self.backbone = ViT(
            img_size=img_size, patch_size=patch_size, embed_dim=768,
            depth=12, num_heads=12, drop_path_rate=drop_path,
            window_size=window_size)
        load_vitdet_checkpoint(self.backbone, args)
        self.neck = SimpleFPN(
            backbone_channel=768, in_channels=[192, 384, 768, 768],
            out_channels=256, num_outs=5)

    @property
    def out_channels(self):
        return 256

    def forward(self, x):
        features = self.neck(self.backbone(x))
        return OrderedDict(
            (str(i), tensor) for i, tensor in enumerate(features))


@register_detection_head("vitdet_fasterrcnn")
class VitDetFasterRCNNHead(DetectionHead):
    """ViTDet-style Mask R-CNN: window-attention ViT-B + SimpleFPN + R-CNN.

    Follows MMDetection ``projects/ViTDet``: window attention (window 14,
    global blocks 2/5/8/11), decomposed relative position bias, anchor scale
    8 at strides 4..64, 2-conv RPN, Shared4Conv1FC box head with LN2d and
    RoIAlign output 7, plus a mask branch (RoIAlign output 14, 4x256 conv
    mask head with LN2d). Pretrained ViT-B weights load into the backbone
    only. The head id stays ``vitdet_fasterrcnn`` for protocol stability.
    """

    architecture_family = "two_stage"
    supports_instance_masks = True

    @classmethod
    def get_search_space(cls):
        return dict(DETECTION_HEAD_SEARCH_SPACES.get(cls.component_name, {}))

    @classmethod
    def get_parameter_specs(cls):
        return {
            "head_box_score_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_detections_per_img": {"type": "int", "low": 1, "high": 1000},
            "rpn_nms_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "box_nms_thresh": {"type": "float", "low": 0.0, "high": 1.0},
        }

    @classmethod
    def required_parameters(cls):
        return (
            "head_box_score_thresh", "head_detections_per_img",
            "rpn_nms_thresh", "box_nms_thresh",
        )

    @classmethod
    def build_model(cls, args):
        from torchvision.models.detection.mask_rcnn import (
            MaskRCNN, MaskRCNNHeads, MaskRCNNPredictor)
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        from torchvision.models.detection.faster_rcnn import (
            FastRCNNConvFCHead, FastRCNNPredictor)
        from torchvision.models.detection.rpn import RPNHead
        from torchvision.ops import MultiScaleRoIAlign

        num_classes = int(getattr(args, "nb_classes", 0))
        if num_classes < 2:
            raise ValueError(
                "vitdet_fasterrcnn requires dataset.num_classes >= 2")
        params = getattr(args, "detection_head_params", None)
        if not isinstance(params, dict):
            raise ValueError(
                "Detection-head parameters must be defined in "
                "task.detection_head.parameters")
        required = set(cls.required_parameters())
        missing = sorted(required.difference(params))
        if missing:
            raise ValueError(
                f"Detection-head config is missing required parameters: "
                f"{missing}")

        backbone = _VitDetBackbone(args)
        rpn_anchor_generator = AnchorGenerator(
            sizes=((32,), (64,), (128,), (256,), (512,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5)
        rpn_head = RPNHead(256, 3, conv_depth=2)
        box_roi_pool = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3", "4"], output_size=7,
            sampling_ratio=0)
        box_head = FastRCNNConvFCHead(
            (256, 7, 7), [256, 256, 256, 256], [1024], norm_layer=LN2d)
        box_predictor = FastRCNNPredictor(1024, num_classes)
        # Mask branch (Mask R-CNN, matches the ViTDet reference): RoIAlign
        # output 14, 4x256 conv mask head with LN2d, 256-dim predictor.
        mask_roi_pool = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3", "4"], output_size=14,
            sampling_ratio=0)
        mask_head = MaskRCNNHeads(
            256, [256, 256, 256, 256], dilation=1, norm_layer=LN2d)
        mask_predictor = MaskRCNNPredictor(256, 256, num_classes)
        return MaskRCNN(
            backbone, num_classes=None,  # box_predictor supplies the classes
            min_size=int(getattr(args, "det_min_size", 640)),
            max_size=int(getattr(args, "det_max_size", 640)),
            image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
            box_loss_type="l1",  # reference uses L1Loss for box regression
            rpn_anchor_generator=rpn_anchor_generator,
            rpn_head=rpn_head,
            rpn_nms_thresh=float(params["rpn_nms_thresh"]),
            box_roi_pool=box_roi_pool,
            box_head=box_head,
            box_predictor=box_predictor,
            mask_roi_pool=mask_roi_pool,
            mask_head=mask_head,
            mask_predictor=mask_predictor,
            box_score_thresh=float(params["head_box_score_thresh"]),
            box_nms_thresh=float(params["box_nms_thresh"]),
            box_detections_per_img=int(params["head_detections_per_img"]),
        )


class _VitDetDenseHead(DetectionHead):
    """Shared contract for one-stage heads on the ViTDet SimpleFPN backbone.

    RetinaNet and FCOS are implemented by torchvision and already obey the
    task's model contract: a loss dictionary for ``model(images, targets)``
    and ``boxes``/``scores``/``labels`` prediction dictionaries for inference.
    Keeping the construction here lets them reuse the MAE-loaded ViTDet
    backbone instead of silently switching the study to a ResNet baseline.
    """

    architecture_family = "one_stage"

    @classmethod
    def get_search_space(cls):
        return dict(DETECTION_HEAD_SEARCH_SPACES.get(cls.component_name, {}))

    @classmethod
    def _parameters(cls, args):
        num_classes = int(getattr(args, "nb_classes", 0))
        if num_classes < 2:
            raise ValueError(
                f"{cls.component_name} requires dataset.num_classes >= 2")
        params = getattr(args, "detection_head_params", None)
        if not isinstance(params, dict):
            raise ValueError(
                "Detection-head parameters must be defined in "
                "task.detection_head.parameters")
        missing = sorted(set(cls.required_parameters()).difference(params))
        if missing:
            raise ValueError(
                f"Detection-head config is missing required parameters: "
                f"{missing}")
        return num_classes, params


@register_detection_head("vitdet_retinanet")
class VitDetRetinaNetHead(_VitDetDenseHead):
    """RetinaNet on the MAE-initialized ViTDet backbone and SimpleFPN."""

    @classmethod
    def get_parameter_specs(cls):
        return {
            "head_score_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_nms_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_detections_per_img": {"type": "int", "low": 1, "high": 1000},
            "head_topk_candidates": {"type": "int", "low": 10, "high": 5000},
        }

    @classmethod
    def required_parameters(cls):
        return tuple(cls.get_parameter_specs())

    @classmethod
    def build_model(cls, args):
        from torchvision.models.detection.retinanet import RetinaNet

        num_classes, params = cls._parameters(args)
        return RetinaNet(
            _VitDetBackbone(args), num_classes,
            min_size=int(getattr(args, "det_min_size", 640)),
            max_size=int(getattr(args, "det_max_size", 640)),
            image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
            score_thresh=float(params["head_score_thresh"]),
            nms_thresh=float(params["head_nms_thresh"]),
            detections_per_img=int(params["head_detections_per_img"]),
            topk_candidates=int(params["head_topk_candidates"]),
        )


@register_detection_head("vitdet_fcos")
class VitDetFCOSHead(_VitDetDenseHead):
    """Anchor-free FCOS on the MAE-initialized ViTDet backbone and SimpleFPN."""

    @classmethod
    def get_parameter_specs(cls):
        return {
            "head_score_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_nms_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_detections_per_img": {"type": "int", "low": 1, "high": 1000},
            "head_topk_candidates": {"type": "int", "low": 10, "high": 5000},
            "fcos_center_sampling_radius": {
                "type": "float", "low": 0.0, "high": 3.0},
        }

    @classmethod
    def required_parameters(cls):
        return tuple(cls.get_parameter_specs())

    @classmethod
    def build_model(cls, args):
        from torchvision.models.detection.fcos import FCOS

        num_classes, params = cls._parameters(args)
        return FCOS(
            _VitDetBackbone(args), num_classes,
            min_size=int(getattr(args, "det_min_size", 640)),
            max_size=int(getattr(args, "det_max_size", 640)),
            image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
            score_thresh=float(params["head_score_thresh"]),
            nms_thresh=float(params["head_nms_thresh"]),
            detections_per_img=int(params["head_detections_per_img"]),
            topk_candidates=int(params["head_topk_candidates"]),
            center_sampling_radius=float(params["fcos_center_sampling_radius"]),
        )


@register_detection_head("vitdet_cascade_rcnn")
class VitDetCascadeRCNNHead(DetectionHead):
    """Three-stage Cascade R-CNN on the MAE-initialized ViTDet + SimpleFPN."""

    architecture_family = "cascade_two_stage"

    @classmethod
    def get_search_space(cls):
        return dict(DETECTION_HEAD_SEARCH_SPACES.get(cls.component_name, {}))

    @classmethod
    def get_parameter_specs(cls):
        return {
            "head_box_score_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "head_detections_per_img": {"type": "int", "low": 1, "high": 1000},
            "rpn_nms_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "box_nms_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "cascade_iou_stage1": {"type": "float", "low": 0.4, "high": 0.8},
            "cascade_iou_stage2": {"type": "float", "low": 0.5, "high": 0.9},
            "cascade_iou_stage3": {"type": "float", "low": 0.6, "high": 0.95},
        }

    @classmethod
    def required_parameters(cls):
        return tuple(cls.get_parameter_specs())

    @classmethod
    def build_model(cls, args):
        from tasks.detection.architectures import CascadeRoIHeads
        from torchvision.models.detection import FasterRCNN
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        from torchvision.models.detection.faster_rcnn import (
            FastRCNNConvFCHead, FastRCNNPredictor)
        from torchvision.models.detection.rpn import RPNHead
        from torchvision.ops import MultiScaleRoIAlign

        num_classes = int(getattr(args, "nb_classes", 0))
        params = getattr(args, "detection_head_params", None)
        if num_classes < 2:
            raise ValueError("vitdet_cascade_rcnn requires dataset.num_classes >= 2")
        if not isinstance(params, dict):
            raise ValueError("Detection-head parameters must be a mapping")
        missing = sorted(set(cls.required_parameters()).difference(params))
        if missing:
            raise ValueError(f"Detection-head config is missing required parameters: {missing}")
        anchor_generator = AnchorGenerator(
            sizes=((32,), (64,), (128,), (256,), (512,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5)
        roi_pool = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3", "4"], output_size=7,
            sampling_ratio=0)
        box_head = FastRCNNConvFCHead(
            (256, 7, 7), [256, 256, 256, 256], [1024], norm_layer=LN2d)
        box_predictor = FastRCNNPredictor(1024, num_classes)
        model = FasterRCNN(
            _VitDetBackbone(args), num_classes=None,
            min_size=int(getattr(args, "det_min_size", 640)),
            max_size=int(getattr(args, "det_max_size", 640)),
            image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
            rpn_anchor_generator=anchor_generator,
            rpn_head=RPNHead(256, 3, conv_depth=2),
            rpn_nms_thresh=float(params["rpn_nms_thresh"]),
            box_roi_pool=roi_pool, box_head=box_head, box_predictor=box_predictor,
            box_score_thresh=float(params["head_box_score_thresh"]),
            box_nms_thresh=float(params["box_nms_thresh"]),
            box_detections_per_img=int(params["head_detections_per_img"]),
        )
        model.roi_heads = CascadeRoIHeads(
            roi_pool, box_head, box_predictor,
            iou_thresholds=(params["cascade_iou_stage1"],
                            params["cascade_iou_stage2"],
                            params["cascade_iou_stage3"]),
            score_thresh=params["head_box_score_thresh"],
            nms_thresh=params["box_nms_thresh"],
            detections_per_img=params["head_detections_per_img"])
        return model


@register_detection_head("vitdet_detr")
class VitDetDETRHead(DetectionHead):
    """DETR family set-prediction detector using the ViTDet feature pyramid."""

    architecture_family = "transformer_set_prediction"

    @classmethod
    def get_search_space(cls):
        return dict(DETECTION_HEAD_SEARCH_SPACES.get(cls.component_name, {}))

    @classmethod
    def get_parameter_specs(cls):
        return {
            "detr_num_queries": {"type": "int", "low": 20, "high": 300},
            "detr_score_thresh": {"type": "float", "low": 0.0, "high": 1.0},
            "detr_detections_per_img": {"type": "int", "low": 1, "high": 1000},
            "detr_feature_size": {"type": "int", "low": 8, "high": 64},
            "detr_encoder_layers": {"type": "int", "low": 1, "high": 6},
            "detr_decoder_layers": {"type": "int", "low": 1, "high": 6},
        }

    @classmethod
    def required_parameters(cls):
        return tuple(cls.get_parameter_specs())

    @classmethod
    def build_model(cls, args):
        from tasks.detection.architectures import VitDetDETR

        num_classes = int(getattr(args, "nb_classes", 0))
        params = getattr(args, "detection_head_params", None)
        if num_classes < 2:
            raise ValueError("vitdet_detr requires dataset.num_classes >= 2")
        if not isinstance(params, dict):
            raise ValueError("Detection-head parameters must be a mapping")
        missing = sorted(set(cls.required_parameters()).difference(params))
        if missing:
            raise ValueError(f"Detection-head config is missing required parameters: {missing}")
        return VitDetDETR(
            _VitDetBackbone(args), num_classes,
            num_queries=int(params["detr_num_queries"]),
            score_thresh=float(params["detr_score_thresh"]),
            detections_per_img=int(params["detr_detections_per_img"]),
            feature_size=int(params["detr_feature_size"]),
            encoder_layers=int(params["detr_encoder_layers"]),
            decoder_layers=int(params["detr_decoder_layers"]),
        )
