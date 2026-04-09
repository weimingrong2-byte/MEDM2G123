"""
视觉不变性条件：将增强视图特征 z1、z2 投影为 Cross-Attention 的上下文序列，
与 UNet 空间特征做交叉注意力，鼓励生成对视角/外观扰动更鲁棒。
"""

from typing import Optional

import torch
import torch.nn as nn


class VisualInvariantProjector(nn.Module):
    """
    将 z1, z2 统一为 [B, L, context_dim] 的上下文 token。

    支持:
        - [B, embed_dim]: 视为单个全局 token，线性投影到 context_dim；
        - [B, C, H, W]: 小型 CNN + 自适应池化得到 token 序列（默认展平为 H'*W' 个 token）。
    """

    def __init__(self, context_dim: int, embed_dim: Optional[int] = None, spatial_channels: Optional[int] = None):
        super().__init__()
        self.context_dim = context_dim
        self.embed_dim = embed_dim
        self.spatial_channels = spatial_channels

        if embed_dim is not None:
            self.vec_proj = nn.Linear(embed_dim, context_dim)
        else:
            self.vec_proj = None

        if spatial_channels is not None:
            hidden = min(256, spatial_channels * 4)
            self.spatial_stem = nn.Sequential(
                nn.Conv2d(spatial_channels, hidden, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv2d(hidden, context_dim, kernel_size=3, padding=1),
            )
        else:
            self.spatial_stem = None

    def _project_vector(self, z: torch.Tensor) -> torch.Tensor:
        # [B, D] -> [B, 1, context_dim]
        if self.vec_proj is None:
            raise ValueError("embed_dim 未设置，无法处理向量形式 z")
        return self.vec_proj(z).unsqueeze(1)

    def _project_spatial(self, z: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, H*W, context_dim]
        if self.spatial_stem is None:
            raise ValueError("spatial_channels 未设置，无法处理空间形式 z")
        h = self.spatial_stem(z)
        b, c, hh, ww = h.shape
        return h.flatten(2).transpose(1, 2).contiguous()

    def forward_single(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 2:
            return self._project_vector(z)
        if z.dim() == 4:
            return self._project_spatial(z)
        raise ValueError("z 应为 [B, embed_dim] 或 [B, C, H, W]")

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        将 z1、z2 的 token 在序列维拼接: [B, L1+L2, context_dim]
        """
        t1 = self.forward_single(z1)
        t2 = self.forward_single(z2)
        return torch.cat([t1, t2], dim=1)


def merge_encoder_and_visual_context(
    encoder_hidden_states: Optional[torch.Tensor],
    visual_tokens: torch.Tensor,
) -> torch.Tensor:
    """
    合并可选的文本/CLIP 上下文与视觉不变性 token。
    encoder_hidden_states: [B, L_text, context_dim] 或 None
    visual_tokens: [B, L_vis, context_dim]
    """
    if encoder_hidden_states is None:
        return visual_tokens
    return torch.cat([encoder_hidden_states, visual_tokens], dim=1)
