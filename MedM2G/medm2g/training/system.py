"""
Text–X-ray 子任务：捆绑对齐编码器、图像 UNet、文本潜空间 Stub、Cross 上下文 V_B 与 f_B。
"""

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from medm2g.training.diffusion_schedules import make_schedule, q_sample
from medm2g.training.encoders import (
    CTextEncoder,
    CXrayEncoder,
    CrossContextEncoderVB,
    TextLatentDiffuserStub,
    XRayAugmentPair,
    sinusoidal_time_embed,
)
from medm2g.training.freeze_utils import (
    freeze_module,
    is_cross_attention_param,
    set_requires_grad_if_name,
    unfreeze_module,
)
from medm2g.unet import MEDM2GUNet2DConditionModel


class DummyVAE(nn.Module):
    """
    占位 VAE：将 X 线插值到 64×64 后经轻卷积映射到 4 通道潜空间（仅 smoke / 无权重依赖）。
    接入真实 SD VAE 时可替换为 AutoencoderKL.encode。
    """

    def __init__(self, latent_ch: int = 4, latent_size: int = 64):
        super().__init__()
        self.latent_ch = latent_ch
        self.latent_size = latent_size
        self.proj = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, latent_ch, 3, padding=1),
        )

    def encode_dummy(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,1,H,W] -> [B,4,64,64]"""
        if x.shape[-2] != self.latent_size or x.shape[-1] != self.latent_size:
            x = torch.nn.functional.interpolate(
                x, size=(self.latent_size, self.latent_size), mode="bilinear", align_corners=False
            )
        return self.proj(x)


class ModalityProjector(nn.Module):
    """将 align 空间特征投影为 UNet 的 modality_embed。"""

    def __init__(self, align_dim: int, modality_dim: int):
        super().__init__()
        self.lin = nn.Linear(align_dim, modality_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class MedM2GTextXRaySystem(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        m = cfg["model"]

        self.align_dim = int(m["align_dim"])
        self.modality_embed_dim = int(m["modality_embed_dim"])
        self.cross_attention_dim = int(m["cross_attention_dim"])
        self.text_feat_dim = int(m.get("text_feat_dim", 768))
        self.text_latent_ch = int(m.get("text_latent_channels", 768))
        self.num_f_b_tokens = int(m.get("num_f_b_tokens", 4))
        self.v_cross_seq_len = int(m.get("v_cross_seq_len", 8))

        self.c_text = CTextEncoder(self.text_feat_dim, self.align_dim)
        self.c_xray = CXrayEncoder(in_channels=int(m.get("xray_channels", 1)), align_dim=self.align_dim)
        self.modality_proj = ModalityProjector(self.align_dim, self.modality_embed_dim)
        self.xray_aug = XRayAugmentPair(
            noise_std=float(m.get("aug_noise_std", 0.02)),
            flip_p=float(m.get("aug_flip_p", 0.5)),
        )

        self.image_unet = MEDM2GUNet2DConditionModel(
            modality_embed_dim=self.modality_embed_dim,
            cross_attention_dim=self.cross_attention_dim,
            z_embed_dim=self.align_dim,
        )

        self.text_diffuser_stub = TextLatentDiffuserStub(channels=self.text_latent_ch)
        self.text_time_dim = 128

        self.v_cross = CrossContextEncoderVB(
            latent_dim=self.text_latent_ch,
            num_tokens=self.num_f_b_tokens,
            cross_dim=self.cross_attention_dim,
            seq_len=self.v_cross_seq_len,
        )

        self.register_parameter(
            "f_B",
            nn.Parameter(torch.randn(self.num_f_b_tokens, self.cross_attention_dim) * 0.02),
        )

        self.use_dummy_vae = bool(m.get("use_dummy_vae", True))
        if self.use_dummy_vae:
            self.vae_bridge = DummyVAE(latent_ch=4, latent_size=64)
        else:
            self.vae_bridge = None

        self.num_train_steps = int(cfg.get("training", {}).get("num_diffusion_steps", 1000))
        _, _, ac = make_schedule(self.num_train_steps, device="cpu")
        self.register_buffer("alphas_cumprod", ac.clone(), persistent=True)

    def encode_image_latent(self, xray: torch.Tensor) -> torch.Tensor:
        """像素 X 线 -> 潜码（dummy VAE 或外部）。"""
        if self.vae_bridge is not None:
            return self.vae_bridge.encode_dummy(xray)
        raise RuntimeError("未配置 VAE：请设置 use_dummy_vae=true 或接入真实 VAE 并实现 encode")

    def apply_phase(self, phase_name: str, trainable: List[str]) -> None:
        """
        按 phase 配置设置 requires_grad。
        trainable 可选关键字: c_text, c_xray, modality_proj, image_unet, image_unet_cross_attn,
        text_diffuser_stub, v_cross, f_B (f_B 为 Parameter，单独处理)
        """
        for p in self.parameters():
            p.requires_grad = False
        self.f_B.requires_grad = False

        want = set(trainable)
        if "c_text" in want:
            unfreeze_module(self.c_text)
        if "c_xray" in want:
            unfreeze_module(self.c_xray)
        if "modality_proj" in want:
            unfreeze_module(self.modality_proj)
        if "v_cross" in want:
            unfreeze_module(self.v_cross)
        if "f_B" in want:
            self.f_B.requires_grad = True
        if "text_diffuser_stub" in want:
            unfreeze_module(self.text_diffuser_stub)

        if "image_unet" in want:
            unfreeze_module(self.image_unet)
        elif "image_unet_cross_attn" in want:
            freeze_module(self.image_unet)
            set_requires_grad_if_name(self.image_unet, is_cross_attention_param, True)

        if self.vae_bridge is not None:
            freeze_module(self.vae_bridge)

    def forward_text_stub(self, z_text: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = sinusoidal_time_embed(t, self.text_time_dim)
        return self.text_diffuser_stub(z_text, te)

    def forward_image_unet_training(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        text_feat: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        cross_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m = self.modality_proj(self.c_text(text_feat))
        return self.image_unet(
            z_t,
            t,
            m,
            z1,
            z2,
            encoder_hidden_states=encoder_hidden_states,
            cross_context=cross_context,
        )

    def build_cross_context(self, z_t_text: torch.Tensor) -> torch.Tensor:
        """V_B([z_t^B, f_B])，用于图像 UNet 的 cross-attn。"""
        return self.v_cross(z_t_text, self.f_B)
