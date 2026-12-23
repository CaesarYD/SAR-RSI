"""Native advanced detection architectures sharing the task model contract.

Both modules return a torchvision-style loss mapping in training and a list of
``boxes``/``scores``/``labels`` mappings in evaluation.  This keeps them
compatible with the existing Optuna, DDP and COCO-evaluation path without a
Detectron2 or MMDetection runtime dependency.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _clip_boxes(boxes, image_shape):
    from torchvision.ops.boxes import clip_boxes_to_image
    return clip_boxes_to_image(boxes, image_shape)


class CascadeRoIHeads(nn.Module):
    """Three-stage Cascade R-CNN RoI head built from torchvision primitives."""

    def __init__(self, box_roi_pool, box_head, box_predictor, *, iou_thresholds,
                 score_thresh, nms_thresh, detections_per_img):
        super().__init__()
        from torchvision.models.detection.roi_heads import RoIHeads

        if len(iou_thresholds) != 3:
            raise ValueError("Cascade R-CNN needs exactly three IoU thresholds")
        # Standard Cascade R-CNN uses progressively stricter assignment and
        # regression weights.  Each stage has independent box-head weights.
        weights = ((10.0, 10.0, 5.0, 5.0),
                   (20.0, 20.0, 10.0, 10.0),
                   (30.0, 30.0, 15.0, 15.0))
        self.stages = nn.ModuleList([
            RoIHeads(
                box_roi_pool, copy.deepcopy(box_head),
                copy.deepcopy(box_predictor),
                fg_iou_thresh=float(iou), bg_iou_thresh=float(iou),
                batch_size_per_image=512, positive_fraction=0.25,
                bbox_reg_weights=stage_weights,
                score_thresh=float(score_thresh), nms_thresh=float(nms_thresh),
                detections_per_img=int(detections_per_img))
            for iou, stage_weights in zip(iou_thresholds, weights)
        ])

    @staticmethod
    def _run_box_head(stage, features, proposals, image_shapes):
        features = stage.box_roi_pool(features, proposals, image_shapes)
        features = stage.box_head(features)
        return stage.box_predictor(features)

    @staticmethod
    def _refine(stage, box_regression, proposals, labels, image_shapes):
        """Decode only foreground regressions; leave background proposals put."""
        decoded = stage.box_coder.decode(box_regression, proposals)
        counts = [proposal.shape[0] for proposal in proposals]
        decoded = decoded.split(counts, dim=0)
        refined = []
        for proposal, decoded_boxes, label, image_shape in zip(
                proposals, decoded, labels, image_shapes):
            result = proposal.detach().clone()
            positive = label > 0
            if positive.any():
                indices = torch.arange(label.numel(), device=label.device)
                chosen = decoded_boxes[indices, label.clamp(max=decoded_boxes.shape[1] - 1)]
                result[positive] = chosen[positive].detach()
            refined.append(_clip_boxes(result, image_shape))
        return refined

    @staticmethod
    def _refine_inference(stage, class_logits, box_regression, proposals,
                          image_shapes):
        decoded = stage.box_coder.decode(box_regression, proposals)
        probabilities = F.softmax(class_logits, dim=-1)
        labels = probabilities[:, 1:].argmax(dim=-1) + 1
        counts = [proposal.shape[0] for proposal in proposals]
        decoded = decoded.split(counts, dim=0)
        labels = labels.split(counts, dim=0)
        refined = []
        for decoded_boxes, label, image_shape in zip(decoded, labels, image_shapes):
            indices = torch.arange(label.numel(), device=label.device)
            refined.append(_clip_boxes(
                decoded_boxes[indices, label.clamp(max=decoded_boxes.shape[1] - 1)],
                image_shape).detach())
        return refined

    def forward(self, features, proposals, image_shapes, targets=None):
        losses = {}
        if self.training:
            if targets is None:
                raise ValueError("Cascade R-CNN requires targets in training")
            current = proposals
            from torchvision.models.detection.roi_heads import fastrcnn_loss
            for index, stage in enumerate(self.stages, start=1):
                current, _, labels, regression_targets = stage.select_training_samples(
                    current, targets)
                class_logits, box_regression = self._run_box_head(
                    stage, features, current, image_shapes)
                loss_classifier, loss_box_reg = fastrcnn_loss(
                    class_logits, box_regression, labels, regression_targets)
                losses[f"loss_classifier_s{index}"] = loss_classifier
                losses[f"loss_box_reg_s{index}"] = loss_box_reg
                if index < len(self.stages):
                    current = self._refine(
                        stage, box_regression, current, labels, image_shapes)
            return [], losses

        current = proposals
        for stage in self.stages[:-1]:
            class_logits, box_regression = self._run_box_head(
                stage, features, current, image_shapes)
            current = self._refine_inference(
                stage, class_logits, box_regression, current, image_shapes)
        final_stage = self.stages[-1]
        class_logits, box_regression = self._run_box_head(
            final_stage, features, current, image_shapes)
        boxes, scores, labels = final_stage.postprocess_detections(
            class_logits, box_regression, current, image_shapes)
        return [
            {"boxes": boxes_i, "scores": scores_i, "labels": labels_i}
            for boxes_i, scores_i, labels_i in zip(boxes, scores, labels)
        ], losses


def _cxcywh_to_xyxy(boxes):
    cx, cy, width, height = boxes.unbind(-1)
    return torch.stack(
        (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2),
        dim=-1)


def _xyxy_to_cxcywh(boxes):
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), dim=-1)


def _linear_sum_assignment(cost):
    """Exact rectangular Hungarian matching, without a SciPy dependency."""
    matrix = np.asarray(cost, dtype=np.float64)
    transposed = matrix.shape[0] > matrix.shape[1]
    if transposed:
        matrix = matrix.T
    rows, columns = matrix.shape
    u = np.zeros(rows + 1)
    v = np.zeros(columns + 1)
    p = np.zeros(columns + 1, dtype=np.int64)
    way = np.zeros(columns + 1, dtype=np.int64)
    for row in range(1, rows + 1):
        p[0] = row
        column0 = 0
        minimum = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta, column1 = np.inf, 0
            for column in range(1, columns + 1):
                if not used[column]:
                    value = matrix[row0 - 1, column - 1] - u[row0] - v[column]
                    if value < minimum[column]:
                        minimum[column], way[column] = value, column0
                    if minimum[column] < delta:
                        delta, column1 = minimum[column], column
            for column in range(columns + 1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                else:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    assignment = [(p[column] - 1, column - 1)
                  for column in range(1, columns + 1) if p[column] != 0]
    assignment = np.asarray(assignment, dtype=np.int64)
    if transposed:
        assignment = assignment[:, [1, 0]]
    return assignment[:, 0], assignment[:, 1]


class VitDetDETR(nn.Module):
    """Compact DETR family detector with ViTDet features and set prediction."""

    def __init__(self, backbone, num_classes, *, num_queries, score_thresh,
                 detections_per_img, feature_size=32, encoder_layers=3,
                 decoder_layers=3):
        super().__init__()
        self.backbone = backbone
        self.num_classes = int(num_classes)
        self.num_queries = int(num_queries)
        self.score_thresh = float(score_thresh)
        self.detections_per_img = int(detections_per_img)
        self.feature_size = int(feature_size)
        self.input_proj = nn.Conv2d(backbone.out_channels, 256, kernel_size=1)
        self.query_embed = nn.Embedding(self.num_queries, 256)
        self.transformer = nn.Transformer(
            d_model=256, nhead=8, num_encoder_layers=int(encoder_layers),
            num_decoder_layers=int(decoder_layers), dim_feedforward=1024,
            dropout=0.1, batch_first=True)
        self.class_embed = nn.Linear(256, self.num_classes)
        self.box_embed = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 4))

    @staticmethod
    def _batch(images):
        sizes = [tuple(image.shape[-2:]) for image in images]
        max_height = max(size[0] for size in sizes)
        max_width = max(size[1] for size in sizes)
        batch = images[0].new_zeros((len(images), 3, max_height, max_width))
        for index, image in enumerate(images):
            batch[index, :, :image.shape[-2], :image.shape[-1]] = image
        return batch, sizes

    @staticmethod
    def _position_encoding(height, width, device, dtype):
        y, x = torch.meshgrid(torch.linspace(0, 1, height, device=device),
                              torch.linspace(0, 1, width, device=device),
                              indexing="ij")
        frequency = torch.arange(64, device=device, dtype=dtype) / 64
        frequency = 10000 ** frequency
        x, y = x[..., None] / frequency, y[..., None] / frequency
        return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=-1).reshape(
            1, height * width, 256)

    def _forward_logits(self, images):
        batch, sizes = self._batch(images)
        # Mirror the other built-in heads' detector normalization.
        batch = (batch - 0.5) / 0.5
        features = self.backbone(batch)
        feature = features["2"] if isinstance(features, dict) else features
        feature = self.input_proj(feature)
        feature = F.adaptive_avg_pool2d(feature, (self.feature_size, self.feature_size))
        source = feature.flatten(2).transpose(1, 2)
        source = source + self._position_encoding(
            self.feature_size, self.feature_size, source.device, source.dtype)
        queries = self.query_embed.weight.unsqueeze(0).expand(source.shape[0], -1, -1)
        decoded = self.transformer(source, queries)
        return self.class_embed(decoded), self.box_embed(decoded).sigmoid(), sizes

    @staticmethod
    def _target_boxes(target, image_size):
        height, width = image_size
        scale = target["boxes"].new_tensor((width, height, width, height))
        return _xyxy_to_cxcywh(target["boxes"] / scale)

    def _match(self, logits, boxes, target_boxes, target_labels):
        from torchvision.ops import generalized_box_iou
        probabilities = logits.softmax(-1)
        class_cost = -probabilities[:, target_labels]
        box_cost = torch.cdist(boxes, target_boxes, p=1)
        giou = generalized_box_iou(
            _cxcywh_to_xyxy(boxes), _cxcywh_to_xyxy(target_boxes))
        cost = class_cost + 5.0 * box_cost - 2.0 * giou
        rows, columns = _linear_sum_assignment(cost.detach().cpu().numpy())
        return (torch.as_tensor(rows, device=logits.device, dtype=torch.long),
                torch.as_tensor(columns, device=logits.device, dtype=torch.long))

    def _losses(self, logits, boxes, targets, sizes):
        from torchvision.ops import generalized_box_iou
        total_ce = logits.new_zeros(())
        total_bbox = logits.new_zeros(())
        total_giou = logits.new_zeros(())
        total_targets = 0
        for prediction_logits, prediction_boxes, target, size in zip(
                logits, boxes, targets, sizes):
            target_boxes = self._target_boxes(target, size)
            target_labels = target["labels"]
            classes = torch.zeros(self.num_queries, dtype=torch.long,
                                  device=prediction_logits.device)
            if target_boxes.numel():
                pred_idx, target_idx = self._match(
                    prediction_logits, prediction_boxes, target_boxes, target_labels)
                classes[pred_idx] = target_labels[target_idx]
                matched_predictions = prediction_boxes[pred_idx]
                matched_targets = target_boxes[target_idx]
                total_bbox = total_bbox + F.l1_loss(
                    matched_predictions, matched_targets, reduction="sum")
                total_giou = total_giou + (1.0 - torch.diag(generalized_box_iou(
                    _cxcywh_to_xyxy(matched_predictions),
                    _cxcywh_to_xyxy(matched_targets)))).sum()
                total_targets += int(target_idx.numel())
            total_ce = total_ce + F.cross_entropy(prediction_logits, classes)
        normalizer = max(total_targets, 1)
        return {
            "loss_detr_ce": total_ce / max(len(targets), 1),
            "loss_detr_bbox": 5.0 * total_bbox / normalizer,
            "loss_detr_giou": 2.0 * total_giou / normalizer,
        }

    def _detections(self, logits, boxes, sizes):
        probabilities = logits.softmax(-1)[..., 1:]
        scores, labels = probabilities.max(-1)
        outputs = []
        for score, label, box, size in zip(scores, labels, boxes, sizes):
            keep = torch.where(score >= self.score_thresh)[0]
            keep = keep[score[keep].argsort(descending=True)[:self.detections_per_img]]
            height, width = size
            scale = box.new_tensor((width, height, width, height))
            outputs.append({
                "boxes": _clip_boxes(_cxcywh_to_xyxy(box[keep]) * scale, size),
                "scores": score[keep], "labels": label[keep] + 1,
            })
        return outputs

    def forward(self, images, targets=None):
        logits, boxes, sizes = self._forward_logits(images)
        if self.training:
            if targets is None:
                raise ValueError("DETR requires targets in training")
            return self._losses(logits, boxes, targets, sizes)
        return self._detections(logits, boxes, sizes)
