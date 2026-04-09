"""
可执行示例：随机张量前向，验证 MEDM2G UNet 各输入输出形状。
"""

import torch

from medm2g import MEDM2GUNet2DConditionModel


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = 2
    modality_dim = 512
    cross_dim = 768

    model = MEDM2GUNet2DConditionModel(
        modality_embed_dim=modality_dim,
        cross_attention_dim=cross_dim,
        z_embed_dim=128,
    ).to(device)

    x = torch.randn(b, 4, 64, 64, device=device)
    t = torch.randint(0, 1000, (b,), device=device, dtype=torch.long)
    m = torch.randn(b, modality_dim, device=device)
    z1 = torch.randn(b, 128, device=device)
    z2 = torch.randn(b, 128, device=device)
    enc = torch.randn(b, 77, cross_dim, device=device)

    eps = model(x, t, m, z1, z2, encoder_hidden_states=enc)
    print("epsilon shape:", eps.shape)
    assert eps.shape == (b, 4, 64, 64)

    # 无文本，仅视觉上下文
    eps2 = model(x, t, m, z1, z2, encoder_hidden_states=None)
    print("epsilon (no text) shape:", eps2.shape)

    # 空间形式 z（需指定 z_spatial_channels）
    model_sp = MEDM2GUNet2DConditionModel(
        modality_embed_dim=modality_dim,
        cross_attention_dim=cross_dim,
        z_spatial_channels=8,
    ).to(device)
    z_sp = torch.randn(b, 8, 32, 32, device=device)
    eps3 = model_sp(x, t, m, z_sp, z_sp)
    print("epsilon (spatial z) shape:", eps3.shape)

    print("demo ok.")

    # 极简训练步示例：对随机噪声目标做 MSE（真实管线需配合 VAE 潜空间与采样器）
    target_eps = torch.randn_like(x)
    loss = torch.nn.functional.mse_loss(eps, target_eps)
    loss.backward()
    print("example training loss:", loss.detach().item())


if __name__ == "__main__":
    main()
