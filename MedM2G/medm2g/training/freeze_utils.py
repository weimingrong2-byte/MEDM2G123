"""冻结/解冻工具，用于多阶段训练中按 phase 切换 requires_grad。"""

from typing import Callable, Dict, Iterator, List, Tuple

import torch.nn as nn


def freeze_module(m: nn.Module) -> None:
    for p in m.parameters():
        p.requires_grad = False


def unfreeze_module(m: nn.Module) -> None:
    for p in m.parameters():
        p.requires_grad = True


def set_requires_grad_if_name(
    model: nn.Module,
    predicate: Callable[[str], bool],
    requires_grad: bool,
) -> List[str]:
    """按参数名批量设置 requires_grad，返回被更新的参数名列表。"""
    touched: List[str] = []
    for name, p in model.named_parameters():
        if predicate(name):
            p.requires_grad = requires_grad
            touched.append(name)
    return touched


def is_cross_attention_param(name: str) -> bool:
    """仅 Cross-Attention（attn2），不含自注意力 attn1。"""
    return ".attn2." in name


def iter_trainable_named_params(model: nn.Module) -> Iterator[Tuple[str, nn.Parameter]]:
    for n, p in model.named_parameters():
        if p.requires_grad:
            yield n, p


def summarize_trainable(model: nn.Module) -> Dict[str, int]:
    """按顶层子模块统计可训练参数个数（用于日志）。"""
    counts: Dict[str, int] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        top = name.split(".")[0] if "." in name else name
        n = p.numel()
        counts[top] = counts.get(top, 0) + n
    return counts


def assert_trainable_subset(expected_trainable_prefixes: List[str], model: nn.Module) -> None:
    """
    断言：所有 requires_grad=True 的参数名至少以 expected 中某一项为前缀。
    expected_trainable_prefixes 例如 ["c_text", "c_xray"]
    """
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not any(name == pref or name.startswith(pref + ".") for pref in expected_trainable_prefixes):
            raise AssertionError(f"意外可训练参数: {name}，期望仅: {expected_trainable_prefixes}")
