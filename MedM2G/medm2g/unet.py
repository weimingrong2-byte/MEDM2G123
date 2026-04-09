"""
MEDM2G UNet：在 SD 1.5 风格 UNet 上增加
1) 多模态向量 m 对全部 ResNet / Transformer Norm 的仿射调制；
2) 视觉不变性 z1、z2 经投影后与（可选）文本特征拼接，作为 Cross-Attention 上下文。

文本编码器（CLIP）为可选依赖，见 medm2g.optional_clip_encoder。
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from medm2g.blocks import (
    CrossAttnDownBlock2D,
    CrossAttnUpBlock2D,
    DownBlock2D,
    Downsample2D,
    UNetMidBlock2DCrossAttn,
    UpBlock2D,
)
from medm2g.time_embedding import TimestepEmbeddingMLP
from medm2g.modality import ModalityAffine, ModulatedGroupNorm
from medm2g.visual_invariant import VisualInvariantProjector, merge_encoder_and_visual_context


class MEDM2GUNet2DConditionModel(nn.Module):
    """
    输入:
        sample: 噪声潜码 x_t，[B, 4, 64, 64]
        timestep: 扩散时间步 t，[B] int64
        modality_embed: 多模态全局嵌入 m，[B, modality_embed_dim]
        z1, z2: 视觉不变性条件（两路增强视图），[B, D] 或 [B, C, H, W]
        encoder_hidden_states: 可选，CLIP 文本特征 [B, L, cross_attention_dim]

    输出:
        预测噪声 epsilon，[B, 4, 64, 64]
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        modality_embed_dim: int = 512,
        cross_attention_dim: int = 768,
        block_out_channels: Tuple[int, ...] = (320, 640, 1280, 1280),
        layers_per_block: Union[int, Tuple[int, ...]] = 2,
        transformer_depth: int = 1,
        z_embed_dim: Optional[int] = None,
        z_spatial_channels: Optional[int] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modality_embed_dim = modality_embed_dim
        self.cross_attention_dim = cross_attention_dim
        self.block_out_channels = block_out_channels

        if isinstance(layers_per_block, int):
            layers_per_block = (layers_per_block,) * len(block_out_channels)
        self.layers_per_block: Tuple[int, ...] = layers_per_block

        model_channels = block_out_channels[0]
        time_embed_dim = model_channels * 4

        # 时间嵌入：正弦维数与 SD 一致取 model_channels
        self.time_proj = TimestepEmbeddingMLP(model_channels, time_embed_dim)

        self.conv_in = nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)

        # ----- Down blocks（前 3 个 CrossAttn，第 4 个无 Transformer）-----
        self.down_blocks = nn.ModuleList()
        out_ch = block_out_channels[0]
        for i in range(len(block_out_channels)):
            in_ch = out_ch
            out_ch = block_out_channels[i]
            is_last = i == len(block_out_channels) - 1
            if not is_last:
                self.down_blocks.append(
                    CrossAttnDownBlock2D(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        temb_channels=time_embed_dim,
                        embed_dim=modality_embed_dim,
                        num_layers=layers_per_block[i],
                        cross_attention_dim=cross_attention_dim,
                        num_attention_heads=8,
                        attention_head_dim=max(1, out_ch // 8),
                        add_downsample=True,
                        transformer_depth=transformer_depth,
                    )
                )
            else:
                self.down_blocks.append(
                    DownBlock2D(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        temb_channels=time_embed_dim,
                        embed_dim=modality_embed_dim,
                        num_layers=layers_per_block[i],
                        add_downsample=False,
                    )
                )

        # ----- Mid -----
        mid_ch = block_out_channels[-1]
        self.mid_block = UNetMidBlock2DCrossAttn(
            in_channels=mid_ch,
            temb_channels=time_embed_dim,
            embed_dim=modality_embed_dim,
            cross_attention_dim=cross_attention_dim,
            num_attention_heads=8,
            attention_head_dim=max(1, mid_ch // 8),
            transformer_depth=transformer_depth,
        )

        # ----- Up blocks（与 SD 1.5 一致：首个 UpBlock2D，后 3 个 CrossAttnUpBlock2D）-----
        reversed_ch: List[int] = list(reversed(block_out_channels))
        reversed_layers = list(reversed(layers_per_block))
        self.up_blocks = nn.ModuleList()

        output_channel = reversed_ch[0]
        for i in range(len(block_out_channels)):
            is_final = i == len(block_out_channels) - 1
            prev_output_channel = output_channel
            output_channel = reversed_ch[i]
            input_channel = reversed_ch[min(i + 1, len(block_out_channels) - 1)]
            num_layers = reversed_layers[i] + 1
            add_upsample = not is_final

            if i == 0:
                self.up_blocks.append(
                    UpBlock2D(
                        in_channels=input_channel,
                        prev_output_channel=prev_output_channel,
                        out_channels=output_channel,
                        temb_channels=time_embed_dim,
                        embed_dim=modality_embed_dim,
                        num_layers=num_layers,
                        add_upsample=add_upsample,
                    )
                )
            else:
                self.up_blocks.append(
                    CrossAttnUpBlock2D(
                        in_channels=input_channel,
                        prev_output_channel=prev_output_channel,
                        out_channels=output_channel,
                        temb_channels=time_embed_dim,
                        embed_dim=modality_embed_dim,
                        num_layers=num_layers,
                        cross_attention_dim=cross_attention_dim,
                        num_attention_heads=8,
                        attention_head_dim=max(1, output_channel // 8),
                        add_upsample=add_upsample,
                        transformer_depth=transformer_depth,
                    )
                )

        # 视觉不变性投影（与 cross_attention_dim 对齐，便于与 CLIP 拼接）
        if z_embed_dim is None and z_spatial_channels is None:
            z_embed_dim = modality_embed_dim
        self.z_embed_dim = z_embed_dim
        self.z_spatial_channels = z_spatial_channels
        self.visual_projector = VisualInvariantProjector(
            context_dim=cross_attention_dim,
            embed_dim=z_embed_dim,
            spatial_channels=z_spatial_channels,
        )

        self.conv_norm_out_affine = ModalityAffine(modality_embed_dim, block_out_channels[0])
        self.conv_norm_out = ModulatedGroupNorm(block_out_channels[0], num_groups=32)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv2d(block_out_channels[0], out_channels, kernel_size=3, padding=1)

    def build_context(
        self,
        modality_embed: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """拼接（可选）文本与 z1、z2 投影，得到 Transformer 交叉注意力上下文。"""
        _ = modality_embed  # m 已通过 Norm 调制注入；此处上下文仅跨模态序列
        vis = self.visual_projector(z1, z2)
        return merge_encoder_and_visual_context(encoder_hidden_states, vis)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        modality_embed: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        cross_context: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor]]:
        """
        modality_embed: [B, modality_embed_dim]
        z1, z2: 同形状，[B, D] 或 [B, C, H, W]（需与构造时的 z_embed_dim / z_spatial_channels 一致）
        cross_context: 若提供则直接作为 Cross-Attention 上下文（如 V_B([z_t^B,f_B])），不再拼接 visual projector。
        """
        assert modality_embed.shape[-1] == self.modality_embed_dim, "modality_embed 维度与模型不一致"

        emb = self.time_proj(timestep)
        hidden_states = self.conv_in(sample)
        if cross_context is not None:
            context = cross_context
        else:
            context = self.build_context(modality_embed, z1, z2, encoder_hidden_states)

        # 与 diffusers 一致：首个元素为 conv_in 输出，供最浅层 skip
        down_block_res_samples: Tuple[torch.Tensor, ...] = (hidden_states,)

        for down_block in self.down_blocks:
            if getattr(down_block, "has_cross_attention", False):
                hidden_states, res_samples = down_block(hidden_states, emb, modality_embed, context)
            else:
                hidden_states, res_samples = down_block(hidden_states, emb, modality_embed)
            down_block_res_samples += res_samples

        hidden_states = self.mid_block(hidden_states, emb, modality_embed, context)

        for i, up_block in enumerate(self.up_blocks):
            res_samples = down_block_res_samples[-len(up_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(up_block.resnets)]

            if getattr(up_block, "has_cross_attention", False):
                hidden_states = up_block(hidden_states, res_samples, emb, modality_embed, context)
            else:
                hidden_states = up_block(hidden_states, res_samples, emb, modality_embed)

        s_out, b_out = self.conv_norm_out_affine(modality_embed)
        hidden_states = self.conv_norm_out(hidden_states, s_out, b_out)
        hidden_states = self.conv_act(hidden_states)
        out = self.conv_out(hidden_states)

        if return_dict:
            return {"sample": out}
        return out
