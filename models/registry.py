"""Shared model construction, checkpoint loading, and capability metadata."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import torch
import torch.nn as nn
from timm.layers import trunc_normal_

from models import hivit as models_hivit
from models import vit as models_vit
from util.pos_embed import interpolate_pos_embed


HIVIT_MODELS = {"hivit_base"}
VIT_MODELS = {
    "vit_base_patch16", "vit_base_patch16_convstem",
    "vit_large_patch16", "vit_huge_patch14",
}


def model_family_from_name(model_name):
    if model_name in HIVIT_MODELS:
        return "hivit"
    if model_name in VIT_MODELS:
        return "vit"
    raise ValueError(f"Unknown model: {model_name!r}")


def model_family(args_or_model):
    family = getattr(args_or_model, "model_family", None)
    if family:
        return family
    name = getattr(args_or_model, "model", None)
    return model_family_from_name(name)


def build_model(args):
    """Build the configured classifier for every execution path."""
    family = model_family(args)
    if family == "hivit":
        model = models_hivit.hivit_base(
            img_size=args.input_size,
            num_classes=args.nb_classes,
            drop_path_rate=args.drop_path,
        )
        # SAR-RSI uses a fixed, non-affine BN before the classifier.
        classifier = model.head
        trunc_normal_(classifier.weight, std=0.01)
        model.head = nn.Sequential(
            nn.BatchNorm1d(
                classifier.in_features, affine=False, eps=1e-6),
            classifier,
        )
        return model
    return models_vit.__dict__[args.model](
        img_size=args.input_size,
        num_classes=args.nb_classes,
        drop_path_rate=args.drop_path,
        global_pool=args.global_pool,
    )


def _extract_model_state(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("Checkpoint 'model' entry must be a state dictionary")
    return {key.removeprefix("module."): value for key, value in state.items()}


def _drop_classifier_state(state):
    for key in tuple(state):
        if key == "head.weight" or key == "head.bias" or key.startswith("head."):
            del state[key]


def load_pretrained_checkpoint(model, args):
    """Load a pretraining checkpoint with family-specific validation."""
    checkpoint_path = os.path.abspath(args.finetune)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False,
            mmap=True)
    except TypeError:
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:  # torch 1.x
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = _extract_model_state(checkpoint)
    _drop_classifier_state(state)
    family = model_family(args)

    if family == "hivit":
        if "absolute_pos_embed" not in state:
            raise ValueError(
                "The checkpoint is not a compatible HiViT checkpoint: "
                "absolute_pos_embed is missing")
        expected_pos = model.absolute_pos_embed.shape
        if state["absolute_pos_embed"].shape != expected_pos:
            raise ValueError(
                "HiViT absolute_pos_embed shape mismatch: "
                f"checkpoint={tuple(state['absolute_pos_embed'].shape)}, "
                f"model={tuple(expected_pos)}")
        if getattr(args, "hivit_map_pretrain_norm", False):
            for suffix in ("weight", "bias"):
                source = f"norm.{suffix}"
                target = f"fc_norm.{suffix}"
                if source in state and target not in state:
                    state[target] = state[source]
        # The MIM pretraining checkpoint owns a decoder-side ``norm`` while
        # the classifier owns ``fc_norm``.  The paper-style default learns
        # fc_norm downstream, so the pretraining norm remains unexpected.
        state.pop("norm.weight", None)
        state.pop("norm.bias", None)
        # MIM checkpoints also contain decoder, mask-token, and handcrafted
        # reconstruction-target tensors. They are pretraining-only assets,
        # not classifier parameters.
        classifier_keys = set(model.state_dict())
        state = {key: value for key, value in state.items()
                 if key in classifier_keys}
        message = model.load_state_dict(state, strict=False)
        allowed_missing = {
            "fc_norm.weight", "fc_norm.bias",
            "head.0.running_mean", "head.0.running_var",
            "head.0.num_batches_tracked",
            "head.1.weight", "head.1.bias",
        }
        missing = set(message.missing_keys)
        unexpected = set(message.unexpected_keys)
        if unexpected or not missing.issubset(allowed_missing):
            raise RuntimeError(
                "Incompatible HiViT checkpoint: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        return message

    interpolate_pos_embed(model, state)
    message = model.load_state_dict(state, strict=False)
    allowed_missing = {"head.weight", "head.bias"}
    if getattr(args, "global_pool", False):
        allowed_missing |= {"fc_norm.weight", "fc_norm.bias"}
    if hasattr(model, "conv_stem") and model.conv_stem:
        allowed_missing |= {
            key for key in message.missing_keys
            if key.startswith("patch_embed.")}
    missing = set(message.missing_keys)
    if set(message.unexpected_keys) or missing != allowed_missing:
        raise RuntimeError(
            "Incompatible ViT checkpoint: "
            f"missing={sorted(missing)}, "
            f"unexpected={sorted(message.unexpected_keys)}")
    trunc_normal_(model.head.weight, std=2e-5)
    return message


def checkpoint_identity(path, include_sha256=False):
    """Return stable checkpoint provenance for study isolation."""
    absolute = os.path.abspath(path)
    stat = os.stat(absolute)
    result = {
        "path": absolute,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if include_sha256:
        result["sha256"] = _checkpoint_sha256(
            absolute, stat.st_size, stat.st_mtime_ns)
    return result


@lru_cache(maxsize=8)
def _checkpoint_sha256(absolute, size, mtime_ns):
    del size, mtime_ns
    digest = hashlib.sha256()
    with open(absolute, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_model_capabilities(model):
    """Machine-readable structure metadata for agent-authored strategies."""
    family = getattr(model, "model_family", "vit")
    blocks = list(getattr(model, "blocks", ()))
    attention = [
        idx for idx, block in enumerate(blocks)
        if getattr(block, "attn", None) is not None]
    patch_merges = [
        idx for idx, block in enumerate(blocks)
        if block.__class__.__name__ == "PatchMerge"]
    dims = {
        idx: int(getattr(block, "dim"))
        for idx, block in enumerate(blocks)
        if hasattr(block, "dim")
    }
    return {
        "model_family": family,
        "num_blocks": len(blocks),
        "attention_block_indices": attention,
        "patch_merge_indices": patch_merges,
        "block_dims": dims,
        "final_norm": "fc_norm" if hasattr(model, "fc_norm") else "norm",
        "classifier": "head",
    }
