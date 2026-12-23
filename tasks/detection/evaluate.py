"""Native COCO-style mAP evaluation (no pycocotools dependency).

Implements the standard COCO protocol: per-class, per-IoU-threshold average
precision with greedy highest-IoU matching, COCO ``ignore`` semantics
(detections matched to ignored ground truth are excluded from TP/FP, and
ignored GT never counts toward the recall denominator), and the 101-point
recall-precision interpolation. Averaging is uniform over classes and the
0.5:0.95 thresholds.

Deliberate simplifications vs pycocotools: no area-subset (small/medium/
large) AP and no ``maxDets`` cutoffs other than a per-image top-N cap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torchvision.ops import box_iou


def mask_iou(masks1, masks2):
    """IoU between two sets of binary masks: (N,H,W) x (M,H,W) -> (N,M).

    Thresholds float masks at 0.5 (Mask R-CNN outputs logits in [0, 1]).
    """
    def _bin(masks):
        return (masks > 0.5) if masks.dtype != torch.bool else masks
    a = _bin(masks1).flatten(1).float()
    b = _bin(masks2).flatten(1).float()
    inter = a @ b.T
    union = a.sum(1, keepdim=True) + b.sum(1).unsqueeze(0) - inter
    return inter / union.clamp(min=1e-6)


def pack_masks(masks):
    """Bit-pack (N, H, W) bool masks -> (bits, shape) for cheap all_gather."""
    if masks is None:
        return None, None
    if isinstance(masks, tuple):
        # Already packed as (bits, shape): pass through (idempotent).
        return masks
    shape = tuple(masks.shape)
    if shape[0] == 0:
        # No detections on this image: reshape(0, -1) is ambiguous for
        # zero-element tensors, so encode an empty bit set explicitly.
        return torch.zeros((0, 0), dtype=torch.uint8), shape
    array = masks.detach().cpu().reshape(shape[0], -1).numpy()
    if array.dtype not in (np.bool_, np.uint8):
        # Defensive: threshold float probability masks at 0.5.
        array = array > 0.5
    bits = np.packbits(array, axis=1)
    return torch.from_numpy(bits), shape


def unpack_masks(bits, shape):
    """Inverse of :func:`pack_masks`; returns (N, H, W) bool."""
    if bits is None:
        return None
    unpacked = np.unpackbits(bits.numpy(), axis=1)[:, :shape[1] * shape[2]]
    return torch.from_numpy(unpacked).reshape(shape).to(torch.bool)


def pack_predictions(predictions):
    """DetectionPrediction dict -> packed tuples for all_gather_object."""
    packed = {}
    for image_id, pred in predictions.items():
        bits, shape = pack_masks(pred.masks)
        packed[image_id] = (pred.boxes, pred.scores, pred.labels, bits, shape)
    return packed


def unpack_predictions(packed):
    """Inverse of :func:`pack_predictions`, masks stay packed (lazy)."""
    predictions = {}
    for image_id, (boxes, scores, labels, bits, shape) in packed.items():
        predictions[image_id] = DetectionPrediction(
            boxes, scores, labels,
            (bits, shape) if bits is not None else None)
    return predictions


def pack_targets(targets):
    """Ground-truth dicts -> packed tuples (masks bit-packed)."""
    packed = {}
    for image_id, target in targets.items():
        masks = target.get("masks")
        bits, shape = pack_masks(
            masks.to(torch.bool) if masks is not None else None)
        packed[image_id] = {
            key: value for key, value in target.items() if key != "masks"}
        packed[image_id]["masks"] = (bits, shape)
    return packed


def unpack_targets(packed):
    """Inverse of :func:`pack_targets`, masks stay packed (lazy)."""
    targets = {}
    for image_id, target in packed.items():
        target = dict(target)
        masks = target.get("masks")
        if masks is not None and masks[0] is not None:
            target["masks"] = (masks[0], masks[1])
        targets[image_id] = target
    return targets


def _materialize_masks(masks):
    """Unpack a (bits, shape) tuple or pass a real tensor through."""
    if isinstance(masks, tuple):
        return unpack_masks(*masks)
    return masks


@dataclass
class DetectionPrediction:
    """Per-image detection results in original image coordinates."""
    boxes: torch.Tensor   # (N, 4) x1y1x2y2
    scores: torch.Tensor  # (N,)
    labels: torch.Tensor  # (N,) int64
    masks: torch.Tensor = None  # (N, H, W) bool, optional (Mask R-CNN)


def compute_ap(recall, precision):
    """COCO 101-point interpolated average precision."""
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 101):
        idx = np.where(mrec >= t)[0][0]
        ap += mpre[idx] / 101.0
    return float(ap)


def evaluate_detection(
        predictions, targets, iou_thresholds=None, max_dets=100):
    """COCO-style mAP over per-image predictions and ground truths.

    Uses pycocotools ``COCOeval`` exactly like mmdetection's ``CocoMetric``
    (bbox and segm metrics); falls back to the native implementation in
    :func:`evaluate_detection_native` when pycocotools is unavailable.

    Args:
        predictions: {image_id: DetectionPrediction}
        targets: {image_id: {"boxes", "labels", "ignore", "iscrowd", "area",
                             "masks"?}}
        iou_thresholds: tuple of IoU thresholds (default 0.5..0.95 step 0.05)
        max_dets: per-image detection cap before matching

    Returns:
        dict with "mAP", "mAP50", "mAP75", "bbox_ap_by_iou",
        "per_class_ap", "num_images", "num_gt", plus
        "mask_mAP"/"mask_mAP50"/"mask_mAP75" when both
        predictions and targets carry instance masks (Mask R-CNN).
    """
    try:
        return evaluate_detection_pycoco(
            predictions, targets, iou_thresholds, max_dets)
    except ImportError:
        return evaluate_detection_native(
            predictions, targets, iou_thresholds, max_dets)


def evaluate_detection_pycoco(
        predictions, targets, iou_thresholds=None, max_dets=100):
    """pycocotools-based evaluation mirroring mmdetection ``CocoMetric``.

    Ground truths and predictions are converted to COCO format (xywh boxes,
    RLE-encoded instance masks, ``ignore``/``iscrowd`` flags) and evaluated
    with ``COCOeval`` for both ``bbox`` and ``segm`` (mask AP uses mask
    area, so bbox is dropped from the segm results — same as mmdet).
    Masks may arrive bit-packed (see :func:`pack_masks`); they are
    materialized one image at a time.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from pycocotools import mask as mask_utils

    classes = sorted({
        int(label) for target in targets.values()
        for label in target["labels"].tolist() if label > 0})
    if not classes:
        return {
            "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0,
            "per_class_ap": {}, "num_images": len(predictions), "num_gt": 0,
        }

    # ---- ground truth -> COCO dataset ----
    images = []
    annotations = []
    num_gt = 0
    for image_id, target in targets.items():
        masks = _materialize_masks(target.get("masks"))
        height = width = 0
        if masks is not None and masks.shape[0]:
            height, width = int(masks.shape[1]), int(masks.shape[2])
        images.append({"id": int(image_id), "width": width, "height": height})
        boxes = target["boxes"]
        labels = target["labels"]
        for i in range(boxes.shape[0]):
            x1, y1, x2, y2 = [float(v) for v in boxes[i]]
            ignore = int(target["ignore"][i]) if "ignore" in target else 0
            if labels[i].item() > 0 and not ignore:
                num_gt += 1
            annotation = {
                "id": len(annotations) + 1,   # coco api ids start at 1
                "image_id": int(image_id),
                "category_id": int(labels[i]),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": float(target["area"][i]) if "area" in target
                else (x2 - x1) * (y2 - y1),
                "iscrowd": int(target["iscrowd"][i])
                if "iscrowd" in target else 0,
                "ignore": ignore,
            }
            if masks is not None and masks.shape[0]:
                rle = mask_utils.encode(np.asfortranarray(
                    masks[i].numpy().astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                annotation["segmentation"] = rle
            annotations.append(annotation)

    dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cls, "name": f"class_{cls}"}
                       for cls in classes],
    }
    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()

    # ---- predictions -> COCO detection results ----
    results = []
    for image_id, prediction in predictions.items():
        masks = _materialize_masks(prediction.masks)
        for i in range(prediction.boxes.shape[0]):
            x1, y1, x2, y2 = [float(v) for v in prediction.boxes[i]]
            item = {
                "image_id": int(image_id),
                "category_id": int(prediction.labels[i]),
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(prediction.scores[i]),
            }
            if masks is not None:
                rle = mask_utils.encode(np.asfortranarray(
                    masks[i].numpy().astype(np.uint8)))
                rle["counts"] = rle["counts"].decode("ascii")
                item["segmentation"] = rle
            results.append(item)
    if not results:
        thresholds = iou_thresholds or tuple(i / 100 for i in range(50, 100, 5))
        return {
            "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0,
            "bbox_ap_by_iou": {f"{value:.2f}": 0.0 for value in thresholds},
            "per_class_ap": {}, "num_images": len(predictions),
            "num_gt": num_gt,
        }

    def _run_eval(iou_type, dt_results):
        dt = coco_gt.loadRes(dt_results)
        coco_eval = COCOeval(coco_gt, dt, iou_type)
        coco_eval.params.imgIds = [img["id"] for img in images]
        coco_eval.params.catIds = list(classes)
        coco_eval.params.maxDets = [1, 10, int(max_dets)]
        if iou_thresholds is not None:
            coco_eval.params.iouThrs = np.array(
                iou_thresholds, dtype=np.float64)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        return coco_eval

    eval_bbox = _run_eval("bbox", results)
    mAP = float(eval_bbox.stats[0])
    ap50 = float(eval_bbox.stats[1])
    ap75 = float(eval_bbox.stats[2])
    precision = eval_bbox.eval["precision"]  # (T, R, K, A, M)
    bbox_ap_by_iou = {}
    for index, threshold in enumerate(eval_bbox.params.iouThrs):
        values = precision[index, :, :, 0, -1]
        valid = values[values > -1]
        bbox_ap_by_iou[f"{float(threshold):.2f}"] = (
            float(valid.mean()) if valid.size else 0.0)
    per_class_ap = {
        cls: float(precision[:, :, k, 0, -1].mean())
        for k, cls in enumerate(classes)}
    result = {
        "mAP": mAP,
        "mAP50": ap50,
        "mAP75": ap75,
        "bbox_ap_by_iou": bbox_ap_by_iou,
        "per_class_ap": per_class_ap,
        "num_images": len(predictions),
        "num_gt": num_gt,
    }

    # ---- segm (mask) AP: drop bbox so area comes from the mask (mmdet) ----
    mask_available = (
        all(getattr(pred, "masks", None) is not None
            for pred in predictions.values())
        and all(target.get("masks") is not None
                for target in targets.values()))
    if mask_available:
        segm_results = [dict(item) for item in results]
        for item in segm_results:
            item.pop("bbox", None)
        eval_segm = _run_eval("segm", segm_results)
        result["mask_mAP"] = float(eval_segm.stats[0])
        result["mask_mAP50"] = float(eval_segm.stats[1])
        result["mask_mAP75"] = float(eval_segm.stats[2])
    return result


def evaluate_detection_native(
        predictions, targets, iou_thresholds=None, max_dets=100):
    """Native COCO-style mAP (no pycocotools); fallback implementation.

    Kept as the fallback when pycocotools is not importable; the primary
    evaluation path is :func:`evaluate_detection_pycoco`.
    """
    if iou_thresholds is None:
        iou_thresholds = tuple(i / 100 for i in range(50, 100, 5))

    classes = sorted({
        int(label) for target in targets.values()
        for label in target["labels"].tolist() if label > 0})

    per_class_ap = {}
    per_class_ap_by_iou = {}
    for cls in classes:
        aps = []
        per_class_ap_by_iou[cls] = {}
        for threshold in iou_thresholds:
            ap = compute_ap(*_match_class(
                predictions, targets, cls, threshold, max_dets))
            aps.append(ap)
            per_class_ap_by_iou[cls][f"{threshold:.2f}"] = ap
        per_class_ap[cls] = float(np.mean(aps))

    if not per_class_ap:
        return {
            "mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0,
            "bbox_ap_by_iou": {
                f"{value:.2f}": 0.0 for value in iou_thresholds},
            "per_class_ap": {}, "num_images": len(predictions), "num_gt": 0,
        }
    mAP = float(np.mean(list(per_class_ap.values())))
    ap50 = float(np.mean([
        compute_ap(*_match_class(predictions, targets, cls, 0.5, max_dets))
        for cls in classes]))
    ap75 = float(np.mean([
        compute_ap(*_match_class(predictions, targets, cls, 0.75, max_dets))
        for cls in classes]))
    num_gt = int(sum(
        ((target["labels"] > 0) & (~target["ignore"])).sum().item()
        for target in targets.values()))
    result = {
        "mAP": mAP,
        "mAP50": ap50,
        "mAP75": ap75,
        "bbox_ap_by_iou": {
            f"{threshold:.2f}": float(np.mean([
                per_class_ap_by_iou[cls][f"{threshold:.2f}"]
                for cls in classes]))
            for threshold in iou_thresholds},
        "per_class_ap": per_class_ap,
        "num_images": len(predictions),
        "num_gt": int(num_gt),
    }

    # Mask branch: same matching protocol, IoU computed on binary masks.
    # Masks may arrive bit-packed (evaluate_det gathers them lazily); the
    # per-image mask-IoU matrices are computed once (they are threshold-
    # independent) and shared across all IoU thresholds, unpacking one image
    # at a time so evaluation never materializes all masks in memory.
    mask_available = all(
        getattr(pred, "masks", None) is not None
        for pred in predictions.values()) and all(
        "masks" in target and target["masks"] is not None
        for target in targets.values())
    if mask_available:
        iou_cache = _build_mask_iou_cache(predictions, targets, max_dets)
        per_class_mask_ap = {}
        for cls in classes:
            aps = [
                compute_ap(*_match_class_masks(
                    predictions, targets, cls, threshold, max_dets,
                    iou_cache))
                for threshold in iou_thresholds
            ]
            per_class_mask_ap[cls] = float(np.mean(aps))
        if per_class_mask_ap:
            result["mask_mAP"] = float(
                np.mean(list(per_class_mask_ap.values())))
            result["mask_mAP50"] = float(np.mean([
                compute_ap(*_match_class_masks(
                    predictions, targets, cls, 0.5, max_dets, iou_cache))
                for cls in classes]))
            result["mask_mAP75"] = float(np.mean([
                compute_ap(*_match_class_masks(
                    predictions, targets, cls, 0.75, max_dets, iou_cache))
                for cls in classes]))
    return result


def _build_mask_iou_cache(predictions, targets, max_dets):
    """Per-image (D', G) mask-IoU matrices, unpacking one image at a time.

    Keys are image ids; values are ``(iou_matrix, score_order)`` where
    ``score_order`` indexes the detections by descending score (already
    capped at ``max_dets``). IoU is threshold-independent, so the 101 COCO
    thresholds reuse these matrices.
    """
    cache = {}
    for image_id, prediction in predictions.items():
        if image_id not in targets:
            continue
        target = targets[image_id]
        if prediction.masks is None or target.get("masks") is None:
            continue
        det_masks = _materialize_masks(prediction.masks)
        gt_masks = _materialize_masks(target["masks"])
        order = prediction.scores.argsort(descending=True)[:max_dets]
        ious = mask_iou(
            det_masks[order].float(), gt_masks.to(torch.bool).float())
        cache[image_id] = (ious, order)
    return cache


def _match_class(predictions, targets, cls, iou_threshold, max_dets):
    """Greedy matching for one class and one IoU threshold.

    Returns (recall, precision) arrays in detection-count order.
    """
    gt_count = 0
    gt_state = {}   # image_id -> (gt_boxes, gt_ignore, matched mask)
    detections = []  # (score, image_id, box)
    for image_id, prediction in predictions.items():
        if image_id not in targets:
            continue
        target = targets[image_id]
        valid = target["labels"] == cls
        gt_boxes = target["boxes"][valid]
        gt_ignore = target["ignore"][valid]
        gt_count += int((~gt_ignore).sum().item())
        gt_state[image_id] = (
            gt_boxes, gt_ignore, torch.zeros(gt_boxes.shape[0], dtype=torch.bool))

        det_mask = prediction.labels == cls
        det_boxes = prediction.boxes[det_mask]
        det_scores = prediction.scores[det_mask]
        if det_boxes.shape[0] > max_dets:
            order = det_scores.argsort(descending=True)[:max_dets]
            det_boxes = det_boxes[order]
            det_scores = det_scores[order]
        for score, box in zip(det_scores.tolist(), det_boxes.unbind(0)):
            detections.append((score, image_id, box))

    # Global greedy matching in descending score order, with per-image
    # ground-truth state (mirrors pycocotools evaluateImg).
    detections.sort(key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    recall = []
    precision = []
    for _score, image_id, box in detections:
        gt_boxes, gt_ignore, matched = gt_state[image_id]
        best = None
        if gt_boxes.shape[0] > 0:
            ious = box_iou(box[None], gt_boxes)[0]
            candidate = ious.argmax().item()
            if (ious[candidate].item() >= iou_threshold
                    and not matched[candidate]):
                best = candidate
        if best is None:
            fp += 1
        elif gt_ignore[best]:
            pass  # ignored match: neither TP nor FP, GT stays unmatched
        else:
            matched[best] = True
            tp += 1
        recall.append(tp / gt_count if gt_count else 0.0)
        precision.append(tp / (tp + fp) if (tp + fp) else 0.0)
    if gt_count == 0 and fp == 0:
        return [1.0], [1.0]
    return recall, precision


def _match_class_masks(predictions, targets, cls, iou_threshold, max_dets,
                       iou_cache):
    """Mask variant of ``_match_class``: IoU on binary instance masks.

    Uses the precomputed per-image mask-IoU matrices from
    ``_build_mask_iou_cache`` (one matrix per image, shared across the IoU
    thresholds), so no mask pixels are materialized here.
    """
    gt_count = 0
    gt_state = {}   # image_id -> (iou_matrix, gt_ignore, matched mask)
    detections = []  # (score, image_id, iou_row)
    for image_id, prediction in predictions.items():
        if image_id not in targets or image_id not in iou_cache:
            continue
        target = targets[image_id]
        valid_gt = target["labels"] == cls
        gt_ignore = target["ignore"][valid_gt]
        gt_count += int((~gt_ignore).sum().item())
        ious_all, order = iou_cache[image_id]
        ious = ious_all[:, valid_gt]
        gt_state[image_id] = (
            ious, gt_ignore, torch.zeros(ious.shape[1], dtype=torch.bool))

        det_cls = (prediction.labels == cls)[order]
        det_scores = prediction.scores[order][det_cls]
        ious_det = ious[det_cls]
        for score, iou_row in zip(det_scores.tolist(), ious_det.unbind(0)):
            detections.append((score, image_id, iou_row))

    detections.sort(key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    recall = []
    precision = []
    for _score, image_id, iou_row in detections:
        ious, gt_ignore, matched = gt_state[image_id]
        best = None
        if iou_row.shape[0] > 0:
            candidate = iou_row.argmax().item()
            if (iou_row[candidate].item() >= iou_threshold
                    and not matched[candidate]):
                best = candidate
        if best is None:
            fp += 1
        elif gt_ignore[best]:
            pass  # ignored match: neither TP nor FP, GT stays unmatched
        else:
            matched[best] = True
            tp += 1
        recall.append(tp / gt_count if gt_count else 0.0)
        precision.append(tp / (tp + fp) if (tp + fp) else 0.0)
    if gt_count == 0 and fp == 0:
        return [1.0], [1.0]
    return recall, precision
