"""
多模态控制：将全局嵌入 m 通过仿射参数注入 GroupNorm / LayerNorm 之后特征（StyleGAN 式 AdaIN 思路）。
"""

from typing import Tuple

import torch
import torch.nn as nn


class ModulatedGroupNorm(nn.Module):
    """
    GroupNorm + 由多模态向量 m 生成的 scale/shift 调制。
    输入:
        x: [B, C, H, W]
        scale, shift: [B, C]
    """

    def __init__(self, num_channels: int, num_groups: int = 32, eps: float = 1e-5):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=False)

    def forward(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        h = self.gn(x)
        s = scale[:, :, None, None]
        b = shift[:, :, None, None]
        return h * (1.0 + s) + b


class ModalityAffine(nn.Module):
    """embed_dim -> 2 * num_channels，为每个 Norm 位置生成 gamma/beta。"""

    def __init__(self, embed_dim: int, num_channels: int):
        super().__init__()
        self.linear = nn.Linear(embed_dim, num_channels * 2)

    def forward(self, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # m: [B, embed_dim]
        g = self.linear(m)
        scale, shift = g.chunk(2, dim=-1)
        return scale, shift


class ModulatedLayerNorm(nn.Module):
    """Transformer 内 LayerNorm 的通道调制（与 GroupNorm 调制形式一致）。"""

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=False)

    def forward(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C], scale/shift: [B, C]
        h = self.ln(x)
        return h * (1.0 + scale[:, None, :]) + shift[:, None, :]
