"""
可选文本编码器：基于 transformers 的 CLIP 文本塔，将字符串编码为 UNet 交叉注意力上下文。

依赖说明（需用户自行安装）:
    pip install transformers

未安装 transformers 时，请勿导入本模块；训练/推理可仅使用多模态嵌入 m 与视觉条件 z1、z2。
"""

from typing import List, Optional, Union

import torch
import torch.nn as nn

try:
    from transformers import CLIPTextModel, CLIPTokenizer
except ImportError:  # pragma: no cover
    CLIPTextModel = None  # type: ignore
    CLIPTokenizer = None  # type: ignore


class OptionalCLIPEncoder(nn.Module):
    """封装 CLIP-L/14 文本编码（768 维），与 SD 1.5 UNet 的 cross_attention_dim 对齐。"""

    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", device: Optional[str] = None):
        super().__init__()
        if CLIPTextModel is None or CLIPTokenizer is None:
            raise ImportError("使用 OptionalCLIPEncoder 请先安装: pip install transformers")
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.text_model = CLIPTextModel.from_pretrained(model_id)
        self._device = device

    def forward(self, prompts: Union[str, List[str]]) -> torch.Tensor:
        if isinstance(prompts, str):
            prompts = [prompts]
        dev = self._device or next(self.text_model.parameters()).device
        tokens = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {k: v.to(dev) for k, v in tokens.items()}
        out = self.text_model(**tokens)
        return out.last_hidden_state
