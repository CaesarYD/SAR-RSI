"""Detection dataset adapter for COCO-format SAR datasets (SSDD).

SSDD layout (``dataset/SSDD/``): COCO JSON annotations under
``annotations/{train,test,test_inshore,test_offshore}.json`` and JPEG images
under ``images/<split>/``. Category ids in the JSON are zero-based
(``{0: ship}``); torchvision expects label 0 to be the background, so the
adapter maps ``category_id -> index(category_ids) + 1``.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from util import misc
from util.datasets_for_tune import get_research_validation_source


def _resize_masks(masks, new_width, new_height):
    """Nearest-neighbour resize of (N, H, W) uint8 instance masks."""
    if masks.shape[0] == 0:
        return masks
    resized = torch.nn.functional.interpolate(
        masks[None].float(), size=(new_height, new_width),
        mode="nearest")[0]
    return resized.to(torch.uint8)


class DetectionTransform:
    """Deterministic keep-ratio resize + square pad, identical for train/test.

    Matches the MMDetection ``Resize(scale, keep_ratio=True) -> Pad(size)``
    reference pipeline: the image is resized so the longer side becomes
    ``pad_size`` (aspect ratio kept, BILINEAR), then centered on a
    ``pad_size`` square canvas with the reference ``pad_val`` 114/255.
    Boxes/masks are carried along consistently. No stochastic augmentation
    (no LSJ random scale/crop, no flip) — train and test share this
    identical transform. Output is ToTensor (0..1); mean/std normalization
    is applied by the model transform.
    """

    def __init__(self, pad_size=1024, pad_val=114 / 255.0):
        self.pad_size = int(pad_size)
        self.pad_val = float(pad_val)

    def __call__(self, image, target):
        # image: PIL Image (any mode) -> (3, H, W) float in [0, 1]
        image = image.convert("RGB")
        width, height = image.size
        image, target = self._resize_to_fit(image, target, width, height)
        image, target = self._pad_to_square(image, target)
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return image, target

    def _resize_to_fit(self, image, target, width, height):
        """Keep-ratio resize so the longer side becomes ``pad_size``."""
        scale_factor = self.pad_size / max(width, height)
        new_width = max(1, round(width * scale_factor))
        new_height = max(1, round(height * scale_factor))
        if (new_width, new_height) == (width, height):
            return image, target
        image = image.resize((new_width, new_height), Image.BILINEAR)
        scale_x = new_width / width
        scale_y = new_height / height
        target["boxes"] = target["boxes"] * torch.tensor(
            [scale_x, scale_y, scale_x, scale_y], dtype=torch.float32)
        if "masks" in target:
            target["masks"] = _resize_masks(
                target["masks"], new_width, new_height)
        return image, target

    def _pad_to_square(self, image, target):
        """Pad a PIL image to (pad_size, pad_size) with pad_val (0..1)."""
        width, height = image.size
        if width == self.pad_size and height == self.pad_size:
            return image, target
        canvas = Image.new(
            "RGB", (self.pad_size, self.pad_size),
            tuple(round(self.pad_val * 255) for _ in range(3)))
        offset_x = (self.pad_size - width) // 2
        offset_y = (self.pad_size - height) // 2
        canvas.paste(image, (offset_x, offset_y))
        target["boxes"] = target["boxes"].clone()
        target["boxes"][:, [0, 2]] += offset_x
        target["boxes"][:, [1, 3]] += offset_y
        if "masks" in target:
            padded = torch.zeros(
                (target["masks"].shape[0], self.pad_size, self.pad_size),
                dtype=torch.uint8)
            padded[:, offset_y:offset_y + height,
                   offset_x:offset_x + width] = target["masks"]
            target["masks"] = padded
        return canvas, target


class DetectionLSJTransform:
    """Stochastic LSJ (large-scale-jitter) training transform for SSDD.

    Mirrors the MMDetection reference train pipeline: RandomFlip(0.5) ->
    RandomResize(ratio ~ U(0.1, 2.0), keep-ratio) -> RandomCrop(1024x1024,
    allow-negative-crop) -> FilterAnnotations(min_gt_bbox_wh=0.01) ->
    Pad(114) -> ToTensor. Output contract identical to
    ``DetectionTransform``: (image, target) -> (3, pad_size, pad_size) float
    image in [0, 1] and a torchvision-style target dict. Randomness uses the
    stdlib ``random`` module (seeded per rank by the task runner), so runs
    are reproducible for a fixed seed.
    """

    def __init__(self, pad_size=1024, pad_val=114 / 255.0,
                 flip_prob=0.5, ratio_range=(0.1, 2.0), crop_size=None,
                 rot_deg=0.0, color_strength=0.0, norm_std=None,
                 erase_prob=0.0):
        self.pad_size = int(pad_size)
        self.pad_val = float(pad_val)
        self.flip_prob = float(flip_prob)
        self.ratio_range = tuple(float(r) for r in ratio_range)
        # Optional crop-window size (<= pad_size): a smaller crop zooms into
        # a region before the canvas pad, adding zoom-style augmentation.
        self.crop_size = (
            int(crop_size) if crop_size is not None else self.pad_size)
        # Optional mechanisms: rotation range (deg), brightness/contrast
        # jitter strength, input normalization std, random-erase probability.
        self.rot_deg = float(rot_deg)
        self.color_strength = float(color_strength)
        self.norm_std = float(norm_std) if norm_std is not None else None
        self.erase_prob = float(erase_prob)

    def __call__(self, image, target):
        # image: PIL Image (any mode) -> (3, H, W) float in [0, 1]
        image = image.convert("RGB")
        # Ordering matches mmdet: flip BEFORE random resize.
        if random.random() < self.flip_prob:
            image, target = self._flip_horizontal(image, target)
        if self.rot_deg > 0.0:
            image, target = self._random_rotate(image, target)
        if self.color_strength > 0.0:
            image = self._color_jitter(image)
        image, target = self._random_resize(image, target)
        image, target = self._random_crop(image, target)
        target = self._filter_annotations(target)
        image, target = self._pad_to_canvas(image, target)
        tensor = torch.from_numpy(
            np.array(image)).permute(2, 0, 1).float() / 255.0
        if self.norm_std is not None:
            # SAR normalization (mean fixed at the classification protocol's
            # value; std is the mechanism variable).
            tensor = (tensor - 0.2109) / self.norm_std
        if self.erase_prob > 0.0 and random.random() < self.erase_prob:
            tensor = self._random_erase(tensor)
        return tensor, target

    def _flip_horizontal(self, image, target):
        width, height = image.size
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        boxes = target["boxes"].clone()
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        target["boxes"] = boxes
        if "masks" in target and target["masks"].shape[0] > 0:
            target["masks"] = target["masks"].flip(-1)
        return image, target

    def _random_rotate(self, image, target):
        """Rotate image/boxes/masks about the center by a random angle."""
        import math
        angle = random.uniform(-self.rot_deg, self.rot_deg)
        if abs(angle) < 1e-3:
            return image, target
        width, height = image.size
        image = image.rotate(angle, resample=Image.BILINEAR,
                             fillcolor=round(self.pad_val * 255))
        theta = math.radians(angle)
        cos_a, sin_a = math.cos(theta), math.sin(theta)
        cx, cy = width / 2.0, height / 2.0
        boxes = target["boxes"].clone()
        x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        corners = torch.stack([
            x0 - cx, y0 - cy, x1 - cx, y0 - cy,
            x0 - cx, y1 - cy, x1 - cx, y1 - cy], dim=1).reshape(-1, 2)
        rx = corners[:, 0] * cos_a - corners[:, 1] * sin_a + cx
        ry = corners[:, 0] * sin_a + corners[:, 1] * cos_a + cy
        rx = rx.reshape(-1, 4)
        ry = ry.reshape(-1, 4)
        boxes = torch.stack(
            [rx.min(dim=1).values, ry.min(dim=1).values,
             rx.max(dim=1).values, ry.max(dim=1).values], dim=1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(width))
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(height))
        target["boxes"] = boxes
        if "masks" in target and target["masks"].shape[0] > 0:
            rotated = []
            for mask in target["masks"]:
                pil_mask = Image.fromarray(mask.numpy())
                pil_mask = pil_mask.rotate(
                    angle, resample=Image.NEAREST, fillcolor=0)
                rotated.append(np.asarray(pil_mask))
            target["masks"] = torch.from_numpy(np.stack(rotated))
        return image, target

    def _color_jitter(self, image):
        from PIL import ImageEnhance
        s = self.color_strength
        brightness = random.uniform(max(0.0, 1.0 - s), 1.0 + s)
        contrast = random.uniform(max(0.0, 1.0 - s), 1.0 + s)
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        return image

    @staticmethod
    def _random_erase(tensor):
        """Erase one random rectangle (2-20% area) with a grey value."""
        _, height, width = tensor.shape
        area = height * width
        for _ in range(10):
            target_area = random.uniform(0.02, 0.2) * area
            aspect = random.uniform(0.3, 3.3)
            h = int(round((target_area * aspect) ** 0.5))
            w = int(round((target_area / aspect) ** 0.5))
            if h >= height or w >= width:
                continue
            x0 = random.randint(0, width - w)
            y0 = random.randint(0, height - h)
            value = random.uniform(0.0, 1.0)
            tensor[:, y0:y0 + h, x0:x0 + w] = value
            break
        return tensor
        return image, target

    def _random_resize(self, image, target):
        """Keep-ratio resize with random scale ratio ~ U(ratio_range).

        Mirrors mmdet RandomResize: target longer side ``int(pad_size *
        ratio)``, new dims rounded half-up (mmcv ``_scale_size``); boxes and
        masks are carried along.
        """
        ratio = random.uniform(*self.ratio_range)
        target_longer = max(1, int(self.pad_size * ratio))
        width, height = image.size
        scale_factor = target_longer / max(width, height)
        new_width = max(1, int(width * scale_factor + 0.5))
        new_height = max(1, int(height * scale_factor + 0.5))
        if (new_width, new_height) == (width, height):
            return image, target
        image = image.resize((new_width, new_height), Image.BILINEAR)
        scale_x = new_width / width
        scale_y = new_height / height
        target["boxes"] = target["boxes"] * torch.tensor(
            [scale_x, scale_y, scale_x, scale_y], dtype=torch.float32)
        if "masks" in target:
            target["masks"] = _resize_masks(
                target["masks"], new_width, new_height)
        return image, target

    def _random_crop(self, image, target):
        """Random absolute-range crop, mmdet RandomCrop semantics.

        The crop size is ``min(dim, pad_size)`` per axis (deterministic);
        only the offset is random and the window always stays in bounds.
        When the image is smaller than the canvas the slice is the whole
        image and the trailing pad fills right/bottom (allow-negative-crop
        behavior). Boxes are shifted, clipped to the crop, and degenerate
        boxes are dropped together with their labels/areas/masks.
        """
        width, height = image.size
        crop_w = min(width, self.crop_size)
        crop_h = min(height, self.crop_size)
        offset_x = random.randint(0, width - crop_w)
        offset_y = random.randint(0, height - crop_h)
        image = image.crop(
            (offset_x, offset_y, offset_x + crop_w, offset_y + crop_h))
        new_w, new_h = image.size

        boxes = target["boxes"].clone()
        boxes[:, [0, 2]] -= offset_x
        boxes[:, [1, 3]] -= offset_y
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0.0, float(new_w))
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0.0, float(new_h))
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        target["boxes"] = boxes
        for key in ("labels", "area", "iscrowd", "ignore"):
            if key in target:
                target[key] = target[key][keep]
        if "masks" in target:
            if target["masks"].shape[0] > 0:
                target["masks"] = target["masks"][keep]
            target["masks"] = target["masks"][
                :, offset_y:offset_y + crop_h, offset_x:offset_x + crop_w]
        return image, target

    def _filter_annotations(self, target):
        """Drop boxes with width or height <= 0.01 (mmdet FilterAnnotations).

        Keep the image even when no boxes remain (torchvision MaskRCNN
        trains fine on empty targets; mmdet would drop the image instead).
        """
        boxes = target["boxes"]
        keep = ((boxes[:, 2] - boxes[:, 0]) > 0.01) & (
            (boxes[:, 3] - boxes[:, 1]) > 0.01)
        if bool(keep.all()):
            return target
        target["boxes"] = boxes[keep]
        for key in ("labels", "area", "iscrowd", "ignore", "masks"):
            if key in target and target[key].shape[0] == boxes.shape[0]:
                target[key] = target[key][keep]
        return target

    def _pad_to_canvas(self, image, target):
        """Pad right/bottom to (pad_size, pad_size) with pad_val (mmdet Pad).

        Anchored top-left, not centered: boxes keep their coordinates and
        masks are zero-padded on the right/bottom.
        """
        width, height = image.size
        if width == self.pad_size and height == self.pad_size:
            return image, target
        canvas = Image.new(
            "RGB", (self.pad_size, self.pad_size),
            tuple(round(self.pad_val * 255) for _ in range(3)))
        canvas.paste(image, (0, 0))
        if "masks" in target and target["masks"].shape[0] > 0:
            padded = torch.zeros(
                (target["masks"].shape[0], self.pad_size, self.pad_size),
                dtype=torch.uint8)
            padded[:, :height, :width] = target["masks"]
            target["masks"] = padded
        return canvas, target


class SSDDDetectionDataset(Dataset):
    """COCO-format detection dataset with torchvision-style targets."""

    def __init__(self, args, split, is_train, transform=None):
        if split == "train":
            ann_path = getattr(args, "detection_train_ann", None)
        else:
            ann_path = getattr(args, "detection_val_ann", None)
        if not ann_path or not os.path.isfile(ann_path):
            raise FileNotFoundError(f"Detection annotation file missing: {ann_path}")
        self.img_dir = os.path.join(
            getattr(args, "detection_img_dir", ""), split)
        self.split = split
        self.is_train = is_train
        self.transform = transform or DetectionTransform()

        category_ids = [int(x) for x in getattr(
            args, "detection_category_ids", [0])]
        self.category_to_label = {
            cid: idx + 1 for idx, cid in enumerate(category_ids)}

        payload = json.loads(Path(ann_path).read_text(encoding="utf-8"))
        self.images = {int(item["id"]): item for item in payload["images"]}
        if split == "train":
            self._apply_train_percent(
                getattr(args, "detection_train_percent", None),
                int(getattr(args, "sampling_seed", None) if getattr(args, "sampling_seed", None) is not None else getattr(args, "seed", 0)))
        annotations = {}
        for ann in payload["annotations"]:
            image_id = int(ann["image_id"])
            if image_id in self.images:
                annotations.setdefault(image_id, []).append(ann)
        self._build_targets(annotations)

    def _apply_train_percent(self, percent, seed):
        """Deterministically keep a fraction of the training images.

        Whole-image sampling: every annotation of a kept image stays, so no
        training image is left without boxes. Mirrors the classification
        ``percent`` protocol (``random.Random(seed)`` over sorted image ids).
        """
        if percent is None or float(percent) <= 0.0:
            return
        if not 0.0 < float(percent) < 1.0:
            raise ValueError(
                "detection_train_percent must be in (0, 1), got "
                f"{percent!r}")
        image_ids = sorted(self.images)
        rng = random.Random(int(seed))
        keep_count = max(1, round(len(image_ids) * float(percent)))
        keep = set(rng.sample(image_ids, keep_count))
        self.images = {
            image_id: self.images[image_id]
            for image_id in image_ids if image_id in keep}

    @staticmethod
    def _polygons_to_mask(polygons, width, height):
        """COCO polygon list -> binary instance mask (H, W) uint8.

        ``segmentation`` is a list of flat [x1, y1, x2, y2, ...] polygons (an
        annotation may have several disjoint polygons, OR-ed together).
        """
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for polygon in polygons or []:
            points = [float(v) for v in polygon]
            if len(points) < 6:
                continue
            draw.polygon(list(zip(points[0::2], points[1::2])),
                         outline=1, fill=1)
        return torch.from_numpy(np.asarray(mask, dtype=np.uint8))

    def _build_targets(self, annotations):
        self.targets = {}
        for image_id, anns in annotations.items():
            boxes, labels, areas, iscrowd, ignore, masks = [], [], [], [], [], []
            image_info = self.images.get(image_id) or {}
            width = int(image_info.get("width", 0))
            height = int(image_info.get("height", 0))
            for ann in anns:
                x, y, w, h = ann["bbox"]
                inter_w = max(0.0, min(x + w, 1e9) - max(x, 0.0))
                inter_h = max(0.0, min(y + h, 1e9) - max(y, 0.0))
                if inter_w * inter_h == 0 or w < 1 or h < 1 \
                        or float(ann.get("area", 0.0)) <= 0:
                    continue
                boxes.append([x, y, x + w, y + h])
                labels.append(self.category_to_label[int(ann["category_id"])])
                areas.append(float(ann.get("area", w * h)))
                iscrowd.append(bool(ann.get("iscrowd", 0)))
                ignore.append(bool(ann.get("ignore", 0)))
                masks.append(self._polygons_to_mask(
                    ann.get("segmentation"), width, height))
            target = {
                "boxes": torch.as_tensor(boxes, dtype=torch.float32),
                "labels": torch.as_tensor(labels, dtype=torch.int64),
                "area": torch.as_tensor(areas, dtype=torch.float32),
                "iscrowd": torch.as_tensor(iscrowd, dtype=torch.bool),
                "ignore": torch.as_tensor(ignore, dtype=torch.bool),
            }
            if masks:
                # (N, H, W) uint8 binary instance masks for Mask R-CNN.
                target["masks"] = torch.stack(masks)
            self.targets[image_id] = target

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_id = list(self.images.keys())[index]
        info = self.images[image_id]
        path = os.path.join(self.img_dir, info["file_name"])
        with Image.open(path) as image:
            target = {
                "boxes": self.targets[image_id]["boxes"].clone(),
                "labels": self.targets[image_id]["labels"].clone(),
                "area": self.targets[image_id]["area"].clone(),
                "iscrowd": self.targets[image_id]["iscrowd"].clone(),
                "ignore": self.targets[image_id]["ignore"].clone(),
                "masks": (self.targets[image_id]["masks"].clone()
                          if "masks" in self.targets[image_id]
                          else torch.zeros(
                              (0, int(info["height"]), int(info["width"])),
                              dtype=torch.uint8)),
                "image_id": image_id,
            }
            return self.transform(image, target)


def detection_collate(batch):
    """Detection batches are lists of (image, target) pairs, not stacked."""
    return tuple(zip(*batch))


def _make_sampler(dataset, is_train):
    """RandomSampler/SequentialSampler per process, DistributedSampler per rank."""
    if misc.get_world_size() > 1:
        return torch.utils.data.DistributedSampler(
            dataset, num_replicas=misc.get_world_size(),
            rank=misc.get_rank(), shuffle=is_train)
    return (torch.utils.data.RandomSampler(dataset) if is_train
            else torch.utils.data.SequentialSampler(dataset))


def build_ssdd_loaders(args, is_train=True):
    """Build train + validation loaders for the configured detection profile.

    The training transform is owned by the augmentation strategy component
    (``ssdd_det``: deterministic keep-ratio pipeline; ``ssdd_det_lsj``:
    stochastic LSJ). The validation split follows
    ``research_validation_source``: "test" reads the test annotation file;
    "train_holdout" is not supported for detection (SSDD has no TRAIN
    holdout concept). Under torchrun the samplers are DistributedSamplers:
    each rank trains on its own shard and evaluates on its own shard of the
    test split (predictions are gathered in ``evaluate_det``).
    """
    # The task augmentation components live in tasks.detection.strategies;
    # import here so the module import graph stays acyclic.
    import tasks.detection.strategies  # noqa: F401
    from strategies.components import get_augmentation_strategy

    augmentation = get_augmentation_strategy(args)
    augmentation.validate_args(args)
    transform = augmentation.build_train_transform(
        args, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    if transform is None:  # defensive fallback
        transform = DetectionTransform(
            pad_size=int(getattr(args, "det_max_size", 1024)))
    dataset = SSDDDetectionDataset(args, "train", is_train=True,
                                   transform=transform)
    train_loader = DataLoader(
        dataset, sampler=_make_sampler(dataset, is_train),
        batch_size=int(args.batch_size),
        num_workers=int(getattr(args, "num_workers", 0)),
        pin_memory=getattr(args, "pin_mem", False), drop_last=False,
        collate_fn=detection_collate)

    source = get_research_validation_source(args)
    if source != "test":
        raise ValueError(
            f"Detection v1 supports validation_source='test' only, "
            f"got {source!r}")
    val_dataset = SSDDDetectionDataset(args, "test", is_train=False)
    val_loader = DataLoader(
        val_dataset, sampler=_make_sampler(val_dataset, False),
        batch_size=int(args.batch_size),
        num_workers=int(getattr(args, "num_workers", 0)),
        pin_memory=getattr(args, "pin_mem", False), drop_last=False,
        collate_fn=detection_collate)
    return train_loader, val_loader


def detection_protocol_identity(args):
    """Canonical protocol fields for detection study/run isolation."""
    return {
        "task": "object_detection",
        "dataset_name": getattr(args, "dataset_name", None),
        "ann_train": str(getattr(args, "detection_train_ann", "")),
        "ann_val": str(getattr(args, "detection_val_ann", "")),
        "img_dir": str(getattr(args, "detection_img_dir", "")),
        "category_ids": [int(x) for x in getattr(
            args, "detection_category_ids", [0])],
        "num_classes": int(getattr(args, "nb_classes", 0)),
        "train_percent": getattr(args, "detection_train_percent", None),
        "validation_source": get_research_validation_source(args),
        "min_size": int(getattr(args, "det_min_size", 640)),
        "max_size": int(getattr(args, "det_max_size", 640)),
        "seed": int(getattr(args, "sampling_seed", None) if getattr(args, "sampling_seed", None) is not None else getattr(args, "seed", 0)),
        "transform": ("detection_lsj"
                      if getattr(args, "augmentation_strategy", None)
                      == "ssdd_det_lsj"
                      else "detection_keep_ratio_fp32"),
    }
