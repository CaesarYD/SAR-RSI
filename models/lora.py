"""Low-rank adaptation (LoRA) for the ViTDet backbone.

Full fine-tuning adapts all ViT-B parameters; on a tiny training subset that
overfits. LoRA freezes the pretrained backbone and trains only low-rank
adapter factors on the attention ``qkv`` projections, retaining the MAE
features while adapting the attention geometry. The FPN/neck and the R-CNN
head remain fully trainable.
"""

import torch
import torch.nn as nn


class LoRAQKV(nn.Module):
    """Frozen qkv projection with a trainable low-rank adapter.

    y = base(x) + (x @ A @ B) * (alpha / rank)

    B is zero-initialized so the adapter starts as the identity on top of
    the pretrained projection.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if base.bias is not None:
            base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        in_features, out_features = base.in_features, base.out_features
        self.A = nn.Parameter(torch.zeros(in_features, self.rank))
        self.B = nn.Parameter(torch.zeros(self.rank, out_features))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x):
        out = self.base(x)
        out = out + (x @ self.A @ self.B) * (self.alpha / self.rank)
        return out


class LoRALinear(nn.Module):
    """Frozen Linear with a trainable low-rank adapter (LoRA on MLP layers)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if base.bias is not None:
            base.bias.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        in_features, out_features = base.in_features, base.out_features
        self.A = nn.Parameter(torch.zeros(in_features, self.rank))
        self.B = nn.Parameter(torch.zeros(self.rank, out_features))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)

    def forward(self, x):
        out = self.base(x)
        out = out + (x @ self.A @ self.B) * (self.alpha / self.rank)
        return out


class BottleneckAdapter(nn.Module):
    """1x1 down-up bottleneck in the MLP, in parallel with the frozen MLP."""

    def __init__(self, in_features: int, hidden_features: int, dim: int):
        super().__init__()
        self.down = nn.Linear(in_features, dim, bias=False)
        self.up = nn.Linear(dim, hidden_features, bias=False)
        self.act = nn.GELU()
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.act(self.down(x)))


class BottleneckMLP(nn.Module):
    """Frozen MLP with a trainable parallel bottleneck adapter."""

    def __init__(self, base_mlp, dim: int):
        super().__init__()
        self.base = base_mlp
        self.bn_adapter = BottleneckAdapter(
            base_mlp.fc1.in_features, base_mlp.fc1.out_features, dim=int(dim))

    def forward(self, x):
        return self.base(x) + self.bn_adapter(x)


def _is_lora(param_name):
    return (".qkv.A" in param_name or ".qkv.B" in param_name
            or ".fc1.A" in param_name or ".fc1.B" in param_name
            or ".fc2.A" in param_name or ".fc2.B" in param_name)


def _is_bottleneck(param_name):
    return ".bn_adapter." in param_name


def apply_lora_to_backbone(model, rank=8, alpha=16.0):
    """Inject LoRA qkv adapters into the ViT backbone of a detector.

    The detector's backbone is ``model.backbone.backbone`` (the ViT). Every
    block's ``attn.qkv`` Linear is wrapped with a trainable low-rank adapter
    and all other backbone parameters are frozen, so only the adapters plus
    the FPN/neck and R-CNN head train.
    """
    backbone = model.backbone.backbone
    replaced = 0
    for block in backbone.blocks:
        attn = block.attn
        qkv = attn.qkv
        if isinstance(qkv, LoRAQKV):
            continue
        attn.qkv = LoRAQKV(qkv, rank=rank, alpha=alpha)
        replaced += 1
    for name, param in backbone.named_parameters():
        if _is_lora(name):
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)
    return replaced


def apply_lora_to_mlp(model, rank=8, alpha=16.0):
    """Inject LoRA adapters on each block's MLP fc1/fc2, freeze the rest."""
    backbone = model.backbone.backbone
    replaced = 0
    for block in backbone.blocks:
        mlp = block.mlp
        if not isinstance(mlp.fc1, LoRALinear):
            mlp.fc1 = LoRALinear(mlp.fc1, rank=rank, alpha=alpha)
            mlp.fc2 = LoRALinear(mlp.fc2, rank=rank, alpha=alpha)
            replaced += 2
    for name, param in backbone.named_parameters():
        if _is_lora(name):
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)
    return replaced


def apply_lora_to_full(model, rank=8, alpha=16.0):
    """Inject LoRA on qkv AND MLP fc1/fc2, freeze the rest of the backbone."""
    backbone = model.backbone.backbone
    replaced = 0
    for block in backbone.blocks:
        attn = block.attn
        if not isinstance(attn.qkv, LoRAQKV):
            attn.qkv = LoRAQKV(attn.qkv, rank=rank, alpha=alpha)
            replaced += 1
        mlp = block.mlp
        if not isinstance(mlp.fc1, LoRALinear):
            mlp.fc1 = LoRALinear(mlp.fc1, rank=rank, alpha=alpha)
            mlp.fc2 = LoRALinear(mlp.fc2, rank=rank, alpha=alpha)
            replaced += 2
    for name, param in backbone.named_parameters():
        if _is_lora(name):
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)
    return replaced


def apply_bottleneck_to_backbone(model, dim=256):
    """Insert 1x1 bottleneck adapters in each MLP, freeze the rest."""
    backbone = model.backbone.backbone
    inserted = 0
    for block in backbone.blocks:
        mlp = block.mlp
        if isinstance(mlp, BottleneckMLP):
            continue
        block.mlp = BottleneckMLP(mlp, dim=int(dim))
        inserted += 1
    for name, param in backbone.named_parameters():
        if _is_bottleneck(name):
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)
    return inserted
