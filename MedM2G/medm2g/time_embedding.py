"""
时间步嵌入：正弦位置编码 + MLP，与 Stable Diffusion UNet 的时间条件注入方式一致。
"""

import math

import torch
import torch.nn as nn


def get_timestep_embedding(timesteps: torch.Tensor, embedding_dim: int, max_period: int = 10000) -> torch.Tensor:
    """标准扩散模型正弦时间嵌入 [batch] -> [batch, embedding_dim]。"""
    half = embedding_dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb


class TimestepEmbeddingMLP(nn.Module):
    """
    将时间步 t 映射为与 ResNet/Transformer 兼容的时间向量。
    输出维度通常为 model_channels * 4（与 SD 1.5 一致），再在各 ResBlock 内线性投影到对应通道。
    """

    def __init__(self, in_channels: int, time_embed_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        # timesteps: [B] 整数或浮点
        t_freq = get_timestep_embedding(timesteps, self.linear_1.in_features)
        return self.linear_2(self.act(self.linear_1(t_freq)))
