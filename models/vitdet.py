"""ViTDet-style backbone and neck, ported to pure PyTorch.

Faithful port of MMDetection's ``projects/ViTDet`` (``vit.py`` and
``simple_fpn.py``) without mmcv/mmengine dependencies:

- ``ViT``: window-attention ViT-B. Window attention in blocks
  (0, 1, 3, 4, 6, 7, 9, 10) with ``window_size=14``; global attention in
  blocks (2, 5, 8, 11). Decomposed relative position bias (zero-init,
  trainable) on every block. Learned absolute position embedding from a
  224-px pretraining grid, bicubic-interpolated to the input grid at forward
  (CLS slot stripped). Outputs a single stride-16 feature map (B, C, H, W).
- ``SimpleFPN``: builds the 4/8/16/32 (+extra 64) stride pyramid from that
  single map (deconv + identity + maxpool, then per-level 1x1 lateral and
  3x3 conv with LN2d).
- ``load_vitdet_checkpoint``: loads an MAE-style ViT-B state dict
  (``{'model': sd}``, timm keys) non-strictly; the only expected missing
  parameters are the ``rel_pos_h`` / ``rel_pos_w`` embeddings.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath


class LN2d(nn.Module):
    """LayerNorm variant over the channel dimension for (B, C, H, W) inputs."""

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


def get_abs_pos(abs_pos, has_cls_token, hw):
    """Interpolate the pretrained absolute position embedding to (h, w)."""
    h, w = hw
    if has_cls_token:
        abs_pos = abs_pos[:, 1:]
    xy_num = abs_pos.shape[1]
    size = int(math.sqrt(xy_num))
    assert size * size == xy_num

    if size != h or size != w:
        new_abs_pos = F.interpolate(
            abs_pos.reshape(1, size, size, -1).permute(0, 3, 1, 2),
            size=(h, w),
            mode='bicubic',
            align_corners=False,
        )
        return new_abs_pos.permute(0, 2, 3, 1)
    return abs_pos.reshape(1, h, w, -1)


def get_rel_pos(q_size, k_size, rel_pos):
    """Extract relative position embeddings for the q/k coordinate offsets."""
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        rel_pos_resized = F.interpolate(
            rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode='linear',
        )
        rel_pos_resized = rel_pos_resized.reshape(-1,
                                                  max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos

    q_coords = torch.arange(q_size)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords -
                       k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def add_decomposed_rel_pos(attn, q, rel_pos_h, rel_pos_w, q_size, k_size):
    """Add decomposed relative position biases to the attention map."""
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = get_rel_pos(q_w, k_w, rel_pos_w)

    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum('bhwc,hkc->bhwk', r_q, Rh)
    rel_w = torch.einsum('bhwc,wkc->bhwk', r_q, Rw)

    attn = (attn.view(B, q_h, q_w, k_h, k_w) + rel_h[:, :, :, :, None] +
            rel_w[:, :, :, None, :]).view(B, q_h * q_w, k_h * k_w)
    return attn


def window_partition(x, window_size):
    """Partition (B, H, W, C) into windows, padding to a multiple."""
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size,
               window_size, C)
    windows = x.permute(0, 1, 3, 2, 4,
                        5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows, window_size, pad_hw, hw):
    """Reverse window_partition, cropping back to the unpadded grid."""
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size,
                     window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


class Attention(nn.Module):
    """Multi-head attention with optional decomposed relative position bias."""

    def __init__(self,
                 dim,
                 num_heads=8,
                 qkv_bias=True,
                 use_rel_pos=False,
                 rel_pos_zero_init=True,
                 input_size=None):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.use_rel_pos = use_rel_pos
        if self.use_rel_pos:
            self.rel_pos_h = nn.Parameter(
                torch.zeros(2 * input_size[0] - 1, head_dim))
            self.rel_pos_w = nn.Parameter(
                torch.zeros(2 * input_size[1] - 1, head_dim))
            if not rel_pos_zero_init:
                nn.init.trunc_normal_(self.rel_pos_h, std=0.02)
                nn.init.trunc_normal_(self.rel_pos_w, std=0.02)

    def forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads,
                                  -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)

        attn = (q * self.scale) @ k.transpose(-2, -1)

        if self.use_rel_pos:
            attn = add_decomposed_rel_pos(attn, q, self.rel_pos_h,
                                          self.rel_pos_w, (H, W), (H, W))

        attn = attn.softmax(dim=-1)
        x = (attn @ v).view(B, self.num_heads, H, W,
                            -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        x = self.proj(x)
        return x


class Mlp(nn.Module):
    """ViT MLP with GELU."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 bias=True, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class Block(nn.Module):
    """Pre-LN transformer block with optional window attention."""

    def __init__(self,
                 dim,
                 num_heads,
                 mlp_ratio=4.0,
                 qkv_bias=True,
                 drop_path=0.0,
                 use_rel_pos=False,
                 rel_pos_zero_init=True,
                 window_size=0,
                 input_size=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            use_rel_pos=use_rel_pos,
            rel_pos_zero_init=rel_pos_zero_init,
            input_size=input_size if window_size == 0 else
            (window_size, window_size),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))
        self.window_size = window_size

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = window_unpartition(x, self.window_size, pad_hw, (H, W))
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """Image to patch embedding: (B, C, H, W) -> (B, H', W', embed_dim)."""

    def __init__(self, kernel_size=(16, 16), stride=(16, 16),
                 padding=(0, 0), in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size,
                              stride=stride, padding=padding)

    def forward(self, x):
        x = self.proj(x)
        return x.permute(0, 2, 3, 1)


class ViT(nn.Module):
    """Window-attention ViT backbone with decomposed relative position bias.

    Follows the ViTDet design: a single stride-16 output feature map that the
    SimpleFPN neck turns into a pyramid. Pretrained MAE ViT-B weights load
    directly (see ``load_vitdet_checkpoint``).
    """

    def __init__(self,
                 img_size=1024,
                 patch_size=16,
                 in_chans=3,
                 embed_dim=768,
                 depth=12,
                 num_heads=12,
                 mlp_ratio=4.0,
                 qkv_bias=True,
                 drop_path_rate=0.0,
                 use_abs_pos=True,
                 use_rel_pos=True,
                 rel_pos_zero_init=True,
                 window_size=14,
                 window_block_indexes=(0, 1, 3, 4, 6, 7, 9, 10),
                 pretrain_img_size=224,
                 pretrain_use_cls_token=True):
        super().__init__()
        self.pretrain_use_cls_token = pretrain_use_cls_token
        self.img_size = img_size

        self.patch_embed = PatchEmbed(
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            in_chans=in_chans,
            embed_dim=embed_dim)

        if use_abs_pos:
            num_patches = (pretrain_img_size // patch_size) * (
                pretrain_img_size // patch_size)
            num_positions = (num_patches +
                             1) if pretrain_use_cls_token else num_patches
            self.pos_embed = nn.Parameter(
                torch.zeros(1, num_positions, embed_dim))
        else:
            self.pos_embed = None

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop_path=dpr[i],
                use_rel_pos=use_rel_pos,
                rel_pos_zero_init=rel_pos_zero_init,
                window_size=window_size if i in window_block_indexes else 0,
                input_size=(img_size // patch_size, img_size // patch_size),
            )
            for i in range(depth)
        ])

        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def no_weight_decay(self):
        return {"pos_embed", "rel_pos_h", "rel_pos_w"}

    def forward(self, x):
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos(self.pos_embed, self.pretrain_use_cls_token,
                                (x.shape[1], x.shape[2]))
        for blk in self.blocks:
            x = blk(x)
        return x.permute(0, 3, 1, 2)


class SimpleFPN(nn.Module):
    """ViTDet simple feature pyramid built from one stride-16 feature map."""

    def __init__(self, backbone_channel, in_channels, out_channels, num_outs):
        super().__init__()
        self.backbone_channel = backbone_channel
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs

        self.fpn1 = nn.Sequential(
            nn.ConvTranspose2d(backbone_channel, backbone_channel // 2, 2, 2),
            LN2d(backbone_channel // 2),
            nn.GELU(),
            nn.ConvTranspose2d(backbone_channel // 2,
                               backbone_channel // 4, 2, 2))
        self.fpn2 = nn.Sequential(
            nn.ConvTranspose2d(backbone_channel, backbone_channel // 2, 2, 2))
        self.fpn3 = nn.Sequential(nn.Identity())
        self.fpn4 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for i in range(self.num_ins):
            self.lateral_convs.append(nn.Sequential(
                nn.Conv2d(in_channels[i], out_channels, 1), LN2d(out_channels)))
            self.fpn_convs.append(nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                LN2d(out_channels)))

    def forward(self, input):
        inputs = [self.fpn1(input), self.fpn2(input), self.fpn3(input),
                  self.fpn4(input)]
        laterals = [lateral(inputs[i])
                    for i, lateral in enumerate(self.lateral_convs)]
        outs = [self.fpn_convs[i](laterals[i]) for i in range(self.num_ins)]
        if self.num_outs > len(outs):
            for _ in range(self.num_outs - self.num_ins):
                outs.append(F.max_pool2d(outs[-1], 1, stride=2))
        return tuple(outs)


def load_vitdet_checkpoint(model, args):
    """Load an MAE-style ViT-B checkpoint into the ViTDet backbone.

    Accepts ``{'model': state_dict}`` (or a bare state dict), strips the
    ``module.`` prefix and the pretraining-only ``cls_token`` / ``norm.*``
    tensors, and loads non-strictly. The only permitted missing parameters
    are the zero-initialized ``rel_pos_h`` / ``rel_pos_w`` embeddings.
    """
    path = getattr(args, "finetune", None)
    if not path:
        raise ValueError("load_vitdet_checkpoint requires args.finetune")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict):
        raise TypeError("Checkpoint 'model' entry must be a state dictionary")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    for key in ("cls_token", "norm.weight", "norm.bias"):
        state.pop(key, None)
    message = model.load_state_dict(state, strict=False)
    allowed_missing = {
        f"blocks.{idx}.attn.rel_pos_h" for idx in range(len(model.blocks))
    } | {
        f"blocks.{idx}.attn.rel_pos_w" for idx in range(len(model.blocks))
    }
    missing = set(message.missing_keys)
    unexpected = set(message.unexpected_keys)
    if unexpected or not missing.issubset(allowed_missing):
        raise RuntimeError(
            "Incompatible ViTDet checkpoint: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    return message
