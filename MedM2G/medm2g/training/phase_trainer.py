"""
按 YAML 配置顺序执行各训练阶段；每个 phase 单独 optimizer.step()，不混用未定义 loss。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import yaml

from medm2g.training.diffusion_schedules import q_sample
from medm2g.training.encoders import barlow_twins_loss, symmetric_infonce
from medm2g.training.freeze_utils import iter_trainable_named_params, summarize_trainable
from medm2g.training.system import MedM2GTextXRaySystem


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def verify_trainable_allowed(system: nn.Module, allowed_substrings: List[str], phase_name: str) -> None:
    """断言每个 requires_grad 参数名至少包含 allowed_substrings 之一（f_B 全名匹配）。"""
    for name, p in system.named_parameters():
        if not p.requires_grad:
            continue
        ok = name == "f_B" or any(s in name for s in allowed_substrings)
        if not ok:
            raise AssertionError(f"[{phase_name}] 非法可训练参数: {name}，允许子串: {allowed_substrings}")


def print_phase_trainable(system: nn.Module, phase_name: str) -> None:
    names = [n for n, p in system.named_parameters() if p.requires_grad]
    summary = summarize_trainable(system)
    total = sum(summary.values())
    print(f"\n=== Phase: {phase_name} | trainable tensors: {len(names)} | total elements: {total} ===")
    for k, v in sorted(summary.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    if len(names) <= 40:
        for n in names:
            print(f"    - {n}")
    else:
        print(f"    ... ({len(names)} names, truncated)")


def build_optimizer(system: nn.Module, lr: float, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    params = [p for _, p in iter_trainable_named_params(system)]
    if not params:
        raise RuntimeError("当前 phase 没有可训练参数")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def dummy_batch(
    b: int,
    device: torch.device,
    text_dim: int = 768,
    xray_size: int = 224,
) -> Dict[str, torch.Tensor]:
    """合成配对数据（smoke test）。"""
    return {
        "text_feat": torch.randn(b, text_dim, device=device),
        "xray": torch.rand(b, 1, xray_size, xray_size, device=device),
    }


def run_phase_align(system: MedM2GTextXRaySystem, opt: torch.optim.Optimizer, batch: Dict[str, torch.Tensor], tau: float) -> float:
    tf = batch["text_feat"]
    x = batch["xray"]
    zt = system.c_text(tf)
    zx = system.c_xray(x)
    loss = symmetric_infonce(zt, zx, temperature=tau)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def run_phase_vi(
    system: MedM2GTextXRaySystem,
    opt: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
    lambda_offdiag: float,
) -> float:
    x = batch["xray"]
    x1, x2 = system.xray_aug(x)
    z1 = system.c_xray(x1)
    z2 = system.c_xray(x2)
    loss = barlow_twins_loss(z1, z2, lambda_offdiag=lambda_offdiag)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def run_phase_ldm_image_fit(
    system: MedM2GTextXRaySystem,
    opt: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
) -> float:
    device = batch["text_feat"].device
    ac = system.alphas_cumprod.to(device)
    x = batch["xray"]
    tf = batch["text_feat"]
    z0 = system.encode_image_latent(x)
    b = z0.shape[0]
    t = torch.randint(0, system.num_train_steps, (b,), device=device, dtype=torch.long)
    noise = torch.randn_like(z0)
    z_t = q_sample(z0, t, noise, ac)
    with torch.no_grad():
        x1, x2 = system.xray_aug(x)
    z1 = system.c_xray(x1)
    z2 = system.c_xray(x2)
    eps_pred = system.forward_image_unet_training(z_t, t, tf, z1, z2, encoder_hidden_states=None)
    loss = nn.functional.mse_loss(eps_pred, noise)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


def run_phase_cross_text_to_xray(
    system: MedM2GTextXRaySystem,
    opt: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
) -> float:
    device = batch["text_feat"].device
    ac = system.alphas_cumprod.to(device)
    x = batch["xray"]
    tf = batch["text_feat"]
    z0_img = system.encode_image_latent(x)
    b = z0_img.shape[0]
    t_img = torch.randint(0, system.num_train_steps, (b,), device=device, dtype=torch.long)
    noise_img = torch.randn_like(z0_img)
    z_t_img = q_sample(z0_img, t_img, noise_img, ac)

    # 文本侧带噪潜变量（不训练 text stub，仅作条件路径输入）
    z0_text = torch.randn(b, system.text_latent_ch, 1, 1, device=device)
    t_txt = torch.randint(0, system.num_train_steps, (b,), device=device, dtype=torch.long)
    noise_txt = torch.randn_like(z0_text)
    z_t_text = q_sample(z0_text, t_txt, noise_txt, ac).detach()

    cross_ctx = system.build_cross_context(z_t_text)
    with torch.no_grad():
        x1, x2 = system.xray_aug(x)
    z1 = system.c_xray(x1)
    z2 = system.c_xray(x2)
    eps_pred = system.forward_image_unet_training(
        z_t_img,
        t_img,
        tf,
        z1,
        z2,
        cross_context=cross_ctx,
    )
    loss = nn.functional.mse_loss(eps_pred, noise_img)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach().cpu())


PHASE_RUNNERS = {
    "align": run_phase_align,
    "vi": run_phase_vi,
    "ldm_image_fit": run_phase_ldm_image_fit,
    "cross_text_to_xray": run_phase_cross_text_to_xray,
}


def train_from_config(cfg: Dict[str, Any], smoke_steps: int = 1) -> None:
    device = torch.device(cfg.get("training", {}).get("device", "cpu"))
    torch.manual_seed(int(cfg.get("training", {}).get("seed", 0)))

    system = MedM2GTextXRaySystem(cfg).to(device)
    tau = float(cfg.get("model", {}).get("infonce_tau", 0.07))
    lambda_vr = float(cfg.get("model", {}).get("lambda_vr_offdiag", 5e-3))

    phases: List[Dict[str, Any]] = cfg["phases"]
    for ph in phases:
        name = ph["name"]
        if name not in PHASE_RUNNERS:
            raise ValueError(f"未知 phase: {name}，可选: {list(PHASE_RUNNERS)}")

        trainable = list(ph["trainable"])
        system.apply_phase(name, trainable)
        print_phase_trainable(system, name)

        allowed = list(ph.get("assert_trainable_contains", []))
        if ph.get("strict_assert_trainable", True) and allowed:
            verify_trainable_allowed(system, allowed, name)

        lr = float(ph.get("lr", 1e-4))
        wd = float(ph.get("weight_decay", 0.0))
        opt = build_optimizer(system, lr=lr, weight_decay=wd)
        epochs = int(ph.get("epochs", 1))
        runner = PHASE_RUNNERS[name]

        for ep in range(epochs):
            for step in range(smoke_steps):
                batch = dummy_batch(int(cfg.get("training", {}).get("batch_size", 2)), device=device)
                if name == "align":
                    loss_v = runner(system, opt, batch, tau)
                elif name == "vi":
                    loss_v = runner(system, opt, batch, lambda_vr)
                else:
                    loss_v = runner(system, opt, batch)
                print(f"  phase={name} epoch={ep} step={step} loss={loss_v:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MedM2G Text–X-ray 多阶段训练")
    parser.add_argument("--config", type=str, default="configs/text_xray_train.yaml")
    parser.add_argument("--smoke_steps", type=int, default=1, help="每 epoch 内 dummy 步数（smoke test）")
    args = parser.parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        raise SystemExit(f"配置文件不存在: {cfg_path}")
    train_from_config(load_config(cfg_path), smoke_steps=args.smoke_steps)


if __name__ == "__main__":
    main()
