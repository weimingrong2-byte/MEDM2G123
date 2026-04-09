"""
Central alignment 与 Visual invariant（Barlow Twins）相关编码器与损失。
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTextEncoder(nn.Module):
    """将固定维文本特征（如 CLIP/BERT 768 维）投影到对齐空间 d_align。"""

    def __init__(self, in_dim: int = 768, align_dim: int = 256, hidden_dim: Optional[int] = None):
        super().__init__()
        h = hidden_dim or align_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.SiLU(),
            nn.Linear(h, align_dim),
        )

    def forward(self, text_features: torch.Tensor) -> torch.Tensor:
        # [B, in_dim] 或 [B, L, in_dim]（后者取均值池化）
        if text_features.dim() == 3:
            text_features = text_features.mean(dim=1)
        return self.net(text_features)


class CXrayEncoder(nn.Module):
    """轻量 CNN，将 X 线图像映射到 align_dim（输入默认 1×224×224 灰度）。"""

    def __init__(self, in_channels: int = 1, align_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(256, 256, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(256, align_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W]
        h = self.stem(x).flatten(1)
        return self.proj(h)


def symmetric_infonce(
    z_text: torch.Tensor,
    z_xray: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    对称 InfoNCE：batch 内配对为正样本。
    z_text, z_xray: [B, D]，已建议在外部 L2 normalize。
    """
    z_t = F.normalize(z_text, dim=-1)
    z_x = F.normalize(z_xray, dim=-1)
    logits = (z_t @ z_x.T) / temperature
    targets = torch.arange(z_t.shape[0], device=z_t.device)
    loss_t2x = F.cross_entropy(logits, targets)
    loss_x2t = F.cross_entropy(logits.T, targets)
    return 0.5 * (loss_t2x + loss_x2t)


def barlow_twins_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    lambda_offdiag: float = 5e-3,
) -> torch.Tensor:
    """
    Barlow Twins：沿 batch 维归一化后叉相关矩阵，对角→1、非对角→0。
    z1, z2: [B, D]
    """
    b, d = z1.shape
    # 沿 batch 维零均值单位方差（与 MedM2G 论文描述一致：batch 维归一化）
    z1_n = (z1 - z1.mean(0, keepdim=True)) / (z1.std(0, keepdim=True) + 1e-6)
    z2_n = (z2 - z2.mean(0, keepdim=True)) / (z2.std(0, keepdim=True) + 1e-6)
    c = (z1_n.T @ z2_n) / b  # [D, D]
    on_diag = torch.diagonal(c)
    loss_on = ((1.0 - on_diag) ** 2).sum()
    off_mask = ~torch.eye(d, dtype=torch.bool, device=c.device)
    loss_off = (c[off_mask] ** 2).sum()
    return loss_on + lambda_offdiag * loss_off


class XRayAugmentPair(nn.Module):
    """确定性 + 轻随机增强，产生两视图（训练时用）。"""

    def __init__(self, noise_std: float = 0.02, flip_p: float = 0.5):
        super().__init__()
        self.noise_std = noise_std
        self.flip_p = flip_p

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B,1,H,W]
        x1 = x + torch.randn_like(x) * self.noise_std
        x2 = x + torch.randn_like(x) * self.noise_std
        if torch.rand(1, device=x.device).item() < self.flip_p:
            x2 = torch.flip(x2, dims=[-1])
        return x1.clamp(0, 1), x2.clamp(0, 1)


class CrossContextEncoderVB(nn.Module):
    """
    论文中 V_B：将模态 B 的带噪潜变量与可学习 f_B 编码为 Cross-Attention 上下文。
    简化：z_t_b [B, C, 1, 1] + f_B [num_tokens, cross_dim] -> [B, seq_len, cross_dim]
    """

    def __init__(
        self,
        latent_dim: int = 768,
        num_tokens: int = 4,
        cross_dim: int = 768,
        seq_len: int = 8,
    ):
        super().__init__()
        self.num_tokens = num_tokens
        self.cross_dim = cross_dim
        in_f = latent_dim + num_tokens * cross_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_f, 1024),
            nn.SiLU(),
            nn.Linear(1024, seq_len * cross_dim),
        )
        self.seq_len = seq_len

    def forward(self, z_t_b: torch.Tensor, f_B: torch.Tensor) -> torch.Tensor:
        """
        z_t_b: [B, C, 1, 1]
        f_B: [num_tokens, cross_dim] 或 [B, num_tokens, cross_dim]
        """
        b = z_t_b.shape[0]
        zf = z_t_b.flatten(1)
        if f_B.dim() == 2:
            fb = f_B.unsqueeze(0).expand(b, -1, -1).flatten(1)
        else:
            fb = f_B.flatten(1)
        h = self.mlp(torch.cat([zf, fb], dim=1))
        return h.view(b, self.seq_len, self.cross_dim)


class TextLatentDiffuserStub(nn.Module):
    """
    简化版「文本侧 LDM」占位：在 768×1×1 潜空间上预测噪声，用于 phase 中冻结/存在性。
    完整论文可替换为真实 UNet。
    """

    def __init__(self, channels: int = 768):
        super().__init__()
        self.channels = channels
        self.net = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Linear(channels, channels),
        )
        self.time_in = nn.Linear(128, channels)

    def forward(self, z: torch.Tensor, t_embed: torch.Tensor) -> torch.Tensor:
        # z: [B, C, 1, 1], t_embed: [B, 128]
        b = z.shape[0]
        zf = z.flatten(1)
        te = self.time_in(t_embed)
        return self.net(zf + te).view(b, self.channels, 1, 1)


def sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """标量时间步 -> [B, dim]（简化）。"""
    half = dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(10000.0, device=t.device)) * torch.arange(0, half, device=t.device) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb
