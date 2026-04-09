"""
Stable Diffusion 1.5 风格的 UNet 构件：ResBlock、SpatialTransformer、Down/Up 块。
集成时间嵌入与多模态 GroupNorm/LayerNorm 调制。
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from medm2g.modality import ModalityAffine, ModulatedGroupNorm, ModulatedLayerNorm


def apply_time_emb(temb: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """temb: [B, time_embed_dim] -> 广播加到 h [B, C, H, W]（与 SD ResNet 第二处卷积前一致）。"""
    return h + temb[:, :, None, None]


class ResnetBlock2D(nn.Module):
    """
    SD 风格 ResNet 块：双卷积 + 时间嵌入注入 + 多模态调制 GroupNorm。
    输入输出: x [B, in_ch, H, W] -> [B, out_ch, H, W]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        embed_dim: int,
        num_groups: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1_affine = ModalityAffine(embed_dim, in_channels)
        self.norm1 = ModulatedGroupNorm(in_channels, num_groups=num_groups)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_emb_proj = nn.Linear(time_embed_dim, out_channels)

        self.norm2_affine = ModalityAffine(embed_dim, out_channels)
        self.norm2 = ModulatedGroupNorm(out_channels, num_groups=num_groups)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.nonlinearity = nn.SiLU()

        self.skip_connection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor, temb: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        h = x
        s1, b1 = self.norm1_affine(m)
        h = self.norm1(h, s1, b1)
        h = self.nonlinearity(h)
        h = self.conv1(h)

        h = h + apply_time_emb(self.time_emb_proj(self.nonlinearity(temb)), h)

        s2, b2 = self.norm2_affine(m)
        h = self.norm2(h, s2, b2)
        h = self.nonlinearity(h)
        h = self.conv2(h)

        return self.skip_connection(x) + h


class GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = x.chunk(2, dim=-1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(
            nn.Linear(dim, inner * 2),
            GEGLU(),
            nn.Linear(inner, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttention(nn.Module):
    """标准多头交叉注意力：Q 来自空间特征，K/V 来自上下文（文本 + 视觉不变性）。"""

    def __init__(self, query_dim: int, context_dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head**-0.5

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        # x: [B, N, Cq], context: [B, L, Cctx]
        b, n, _ = x.shape
        h = self.heads
        d = self.dim_head

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q = q.view(b, n, h, d).transpose(1, 2).reshape(b * h, n, d)
        k = k.view(b, -1, h, d).transpose(1, 2).reshape(b * h, -1, d)
        v = v.view(b, -1, h, d).transpose(1, 2).reshape(b * h, -1, d)

        sim = torch.bmm(q, k.transpose(-1, -2)) * self.scale
        attn = sim.softmax(dim=-1)
        out = torch.bmm(attn, v)
        out = out.view(b, h, n, d).transpose(1, 2).reshape(b, n, h * d)
        return self.to_out(out)


class BasicTransformerBlock(nn.Module):
    """
    SpatialTransformer 内的基本块：自注意力 + 交叉注意力 + 前馈；LayerNorm 由 m 调制。
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        embed_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = num_attention_heads * attention_head_dim

        self.heads = num_attention_heads
        self.dim_head = attention_head_dim

        # 三个 LayerNorm 各用一组 (scale, shift)，由同一线性从 m 生成
        self.mod_affine = nn.Linear(embed_dim, dim * 6)

        self.norm1 = ModulatedLayerNorm(dim)
        self.attn1 = CrossAttention(
            query_dim=dim,
            context_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
        )

        self.norm2 = ModulatedLayerNorm(dim)
        self.attn2 = CrossAttention(
            query_dim=dim,
            context_dim=cross_attention_dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
        )

        self.norm3 = ModulatedLayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, hidden_states: torch.Tensor, context: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        g = self.mod_affine(m)
        s1, b1, s2, b2, s3, b3 = g.chunk(6, dim=-1)

        # Self-attention（上下文为自身）
        x = hidden_states
        x = self.norm1(x, s1, b1)
        x = self.attn1(x, context=x) + hidden_states

        # Cross-attention（文本 + 视觉不变性）
        h = x
        x = self.norm2(x, s2, b2)
        x = self.attn2(x, context=context) + h

        h = x
        x = self.norm3(x, s3, b3)
        x = self.ff(x) + h
        return x


class SpatialTransformer(nn.Module):
    """
    参考 SD UNet：在 ResNet 之后对特征做空间域 Transformer，跨注意力到 encoder + 视觉上下文。
    输入: x [B, C, H, W], context [B, L, cross_attention_dim], m [B, embed_dim]
    输出: [B, C, H, W]
    入口 GroupNorm 亦由多模态 m 仿射调制，与 ResNet 内 Norm 策略一致。
    """

    def __init__(
        self,
        in_channels: int,
        num_attention_heads: int,
        attention_head_dim: int,
        cross_attention_dim: int,
        embed_dim: int,
        depth: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        inner_dim = num_attention_heads * attention_head_dim
        self.norm_in_affine = ModalityAffine(embed_dim, in_channels)
        self.norm = ModulatedGroupNorm(in_channels, num_groups=32)
        self.proj_in = nn.Conv2d(in_channels, inner_dim, kernel_size=1)
        self.transformer_blocks = nn.ModuleList(
            [
                BasicTransformerBlock(
                    dim=inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    embed_dim=embed_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.proj_out = nn.Conv2d(inner_dim, in_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, context: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_in = x
        s0, b0 = self.norm_in_affine(m)
        x = self.norm(x, s0, b0)
        x = self.proj_in(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        for block in self.transformer_blocks:
            x = block(x, context=context, m=m)
        x = x.transpose(1, 2).view(b, -1, h, w)
        x = self.proj_out(x)
        return x_in + x


class Downsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class CrossAttnDownBlock2D(nn.Module):
    """
    CrossAttnDownBlock：若干 ResNet + SpatialTransformer，末尾可选下采样。
    """

    has_cross_attention = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        embed_dim: int,
        num_layers: int,
        cross_attention_dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        add_downsample: bool,
        transformer_depth: int = 1,
    ):
        super().__init__()
        self.resnets = nn.ModuleList()
        self.attentions = nn.ModuleList()

        ch_in = in_channels
        for _ in range(num_layers):
            self.resnets.append(ResnetBlock2D(ch_in, out_channels, temb_channels, embed_dim))
            self.attentions.append(
                SpatialTransformer(
                    out_channels,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    embed_dim=embed_dim,
                    depth=transformer_depth,
                )
            )
            ch_in = out_channels

        self.downsamplers = nn.ModuleList()
        if add_downsample:
            self.downsamplers.append(Downsample2D(out_channels))

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        m: torch.Tensor,
        context: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        output_states = ()
        for resnet, attn in zip(self.resnets, self.attentions):
            hidden_states = resnet(hidden_states, temb, m)
            hidden_states = attn(hidden_states, context, m)
            output_states = output_states + (hidden_states,)
        for down in self.downsamplers:
            hidden_states = down(hidden_states)
            output_states = output_states + (hidden_states,)
        return hidden_states, output_states


class DownBlock2D(nn.Module):
    """第 4 个下采样块：仅 ResNet + 下采样，无 SpatialTransformer。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temb_channels: int,
        embed_dim: int,
        num_layers: int,
        add_downsample: bool,
    ):
        super().__init__()
        self.resnets = nn.ModuleList()
        ch_in = in_channels
        for _ in range(num_layers):
            self.resnets.append(ResnetBlock2D(ch_in, out_channels, temb_channels, embed_dim))
            ch_in = out_channels
        self.downsamplers = nn.ModuleList()
        if add_downsample:
            self.downsamplers.append(Downsample2D(out_channels))

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        output_states = ()
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb, m)
            output_states = output_states + (hidden_states,)
        for down in self.downsamplers:
            hidden_states = down(hidden_states)
            output_states = output_states + (hidden_states,)
        return hidden_states, output_states


class CrossAttnUpBlock2D(nn.Module):
    """
    CrossAttnUpBlock2D：与 diffusers / SD 1.5 一致的 skip 通道逻辑。
    每个 ResNet 的 in_channels = resnet_in_channels + res_skip_channels（最后一层使用 block 的 in_channels 作为 skip 宽）。
    """

    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        embed_dim: int,
        num_layers: int,
        cross_attention_dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        add_upsample: bool,
        transformer_depth: int = 1,
    ):
        super().__init__()
        self.has_cross_attention = True
        resnets = []
        attentions = []
        for i in range(num_layers):
            res_skip_channels = in_channels if (i == num_layers - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels
            resnets.append(
                ResnetBlock2D(resnet_in_channels + res_skip_channels, out_channels, temb_channels, embed_dim)
            )
            attentions.append(
                SpatialTransformer(
                    out_channels,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    cross_attention_dim=cross_attention_dim,
                    embed_dim=embed_dim,
                    depth=transformer_depth,
                )
            )
        self.resnets = nn.ModuleList(resnets)
        self.attentions = nn.ModuleList(attentions)
        self.upsamplers = nn.ModuleList([Upsample2D(out_channels)]) if add_upsample else nn.ModuleList()

    def forward(
        self,
        hidden_states: torch.Tensor,
        res_hidden_states_tuple: Tuple[torch.Tensor, ...],
        temb: torch.Tensor,
        m: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        for resnet, attn in zip(self.resnets, self.attentions):
            res_hidden_states = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]
            hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)
            hidden_states = resnet(hidden_states, temb, m)
            hidden_states = attn(hidden_states, context, m)
        for up in self.upsamplers:
            hidden_states = up(hidden_states)
        return hidden_states


class UpBlock2D(nn.Module):
    """
    普通 UpBlock2D（首个上采样块，无 SpatialTransformer），
    ResNet 的通道拼接规则与 diffusers.UpBlock2D 一致。
    """

    def __init__(
        self,
        in_channels: int,
        prev_output_channel: int,
        out_channels: int,
        temb_channels: int,
        embed_dim: int,
        num_layers: int,
        add_upsample: bool,
    ):
        super().__init__()
        resnets = []
        for i in range(num_layers):
            res_skip_channels = in_channels if (i == num_layers - 1) else out_channels
            resnet_in_channels = prev_output_channel if i == 0 else out_channels
            resnets.append(
                ResnetBlock2D(resnet_in_channels + res_skip_channels, out_channels, temb_channels, embed_dim)
            )
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = nn.ModuleList([Upsample2D(out_channels)]) if add_upsample else nn.ModuleList()

    def forward(
        self,
        hidden_states: torch.Tensor,
        res_hidden_states_tuple: Tuple[torch.Tensor, ...],
        temb: torch.Tensor,
        m: torch.Tensor,
    ) -> torch.Tensor:
        for resnet in self.resnets:
            res_hidden_states = res_hidden_states_tuple[-1]
            res_hidden_states_tuple = res_hidden_states_tuple[:-1]
            hidden_states = torch.cat([hidden_states, res_hidden_states], dim=1)
            hidden_states = resnet(hidden_states, temb, m)
        for up in self.upsamplers:
            hidden_states = up(hidden_states)
        return hidden_states


class UNetMidBlock2DCrossAttn(nn.Module):
    """中间块：ResNet + SpatialTransformer + ResNet。"""

    def __init__(
        self,
        in_channels: int,
        temb_channels: int,
        embed_dim: int,
        cross_attention_dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        transformer_depth: int = 1,
    ):
        super().__init__()
        self.resnet_1 = ResnetBlock2D(in_channels, in_channels, temb_channels, embed_dim)
        self.attn = SpatialTransformer(
            in_channels,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            cross_attention_dim=cross_attention_dim,
            embed_dim=embed_dim,
            depth=transformer_depth,
        )
        self.resnet_2 = ResnetBlock2D(in_channels, in_channels, temb_channels, embed_dim)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, m: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        hidden_states = self.resnet_1(hidden_states, temb, m)
        hidden_states = self.attn(hidden_states, context, m)
        hidden_states = self.resnet_2(hidden_states, temb, m)
        return hidden_states
