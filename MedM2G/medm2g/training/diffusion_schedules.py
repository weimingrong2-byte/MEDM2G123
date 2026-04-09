"""DDPM 线性 β 调度，用于潜空间噪声采样（与 LDM 常见设定一致）。"""

from typing import Tuple

import torch


def linear_beta_schedule(num_steps: int, beta_start: float = 0.00085, beta_end: float = 0.012, device=None) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_steps, device=device)


def make_schedule(num_steps: int, device=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    betas = linear_beta_schedule(num_steps, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


def q_sample(z0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:
    """z_t = sqrt(ab)*z0 + sqrt(1-ab)*noise"""
    ab = alphas_cumprod[t].view(-1, 1, 1, 1)
    return ab.sqrt() * z0 + (1.0 - ab).sqrt() * noise
