import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class HexVoxelMappingLogic:
    """
    模拟将密集三维空间坐标映射到稀疏六边形体素网格的核心逻辑，
    用于降低泛能源数字孪生可视化系统的渲染开销。
    """
    def __init__(self, hex_radius=4.0):
        self.hex_radius = hex_radius
        self.dx = hex_radius * 1.732
        self.dy = hex_radius * 1.5

    def map_to_hex_grid(self, points_3d):
        """
        将连续的 [X, Y, Z] 坐标张量映射为离散的 [Q, R, S] 六边形轴向坐标。
        """
        x = points_3d[:, 0]
        y = points_3d[:, 1]
        z = points_3d[:, 2]

        q = (x * 1.732 / 3.0 - y / 3.0) / self.hex_radius
        r = (y * 2.0 / 3.0) / self.hex_radius
        s = -q - r

        q_round = torch.round(q)
        r_round = torch.round(r)
        s_round = torch.round(s)

        q_diff = torch.abs(q_round - q)
        r_diff = torch.abs(r_round - r)
        s_diff = torch.abs(s_round - s)

        mask_q = (q_diff > r_diff) & (q_diff > s_diff)
        mask_r = ~mask_q & (r_diff > s_diff)

        q_round = torch.where(mask_q, -r_round - s_round, q_round)
        r_round = torch.where(mask_r, -q_round - s_round, r_round)

        z_bin = torch.round(z / (self.hex_radius * 2))
        return torch.stack([q_round, r_round, z_bin], dim=1)


# ══════════════════════════════════════════════════════════════════
#  优化后的 Hex-GAN 架构
#  改进点：
#  1. ResBlock 残差块 — 梯度直通，支持更深网络
#  2. Spectral Normalization — 稳定判别器训练
#  3. Dropout 正则化 — 防止过拟合
#  4. 跳跃连接 — 保留空间信息
#  5. 多尺度判别器 — 更精细的真假判断
# ══════════════════════════════════════════════════════════════════


class ResBlock3D(nn.Module):
    """3D 残差块：Conv → BN → ReLU → Conv → BN + Skip Connection"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)
        self.dropout = nn.Dropout3d(0.2)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class HexGANGenerator(nn.Module):
    """
    优化后的生成器网络：
    - 3 层编码 + 2 个 ResBlock + 跳跃连接
    - 输出稀疏概率掩码 (mask)，1=激活体素, 0=剪枝
    """
    def __init__(self, input_channels, output_channels):
        super().__init__()

        # 编码路径
        self.enc1 = nn.Sequential(
            nn.Conv3d(input_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
        )

        # 残差瓶颈
        self.res_blocks = nn.Sequential(
            ResBlock3D(256),
            ResBlock3D(256),
        )

        # 解码路径（转置卷积上采样）
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # 跳跃连接融合：enc2(128) + dec2(128) → 128
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # 输出层：生成稀疏掩码
        self.out_conv = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, output_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        x: (B, C, D, H, W) — 伪矩形填充的六边形网格输入
        返回: (B, out_ch, H', W') — 稀疏体素激活概率掩码
        """
        # 编码
        e1 = self.enc1(x)                           # (B, 64, D, H, W)
        e2 = self.enc2(e1)                          # (B, 128, D/2, H/2, W/2)
        e3 = self.enc3(e2)                          # (B, 256, D/4, H/4, W/4)

        # 残差瓶颈
        bottleneck = self.res_blocks(e3)            # (B, 256, D/4, H/4, W/4)

        # 全局平均池化压缩深度维度 → 2D 特征图
        pooled = bottleneck.mean(dim=2)             # (B, 256, H/4, W/4)

        # 解码
        d2 = self.dec2(pooled)                      # (B, 128, H/2, W/2)

        # 跳跃连接：将 e2 的空间信息融合
        skip = F.interpolate(e2.mean(dim=2), size=d2.shape[-2:], mode='bilinear', align_corners=False)
        fused = self.fuse(torch.cat([skip, d2], dim=1))  # (B, 128, H/2, W/2)

        # 上采样到原始分辨率并输出掩码
        out = F.interpolate(fused, size=(x.size(3), x.size(4)), mode='bilinear', align_corners=False)
        mask = self.out_conv(out)                   # (B, out_ch, H, W)
        return mask


class HexGANDiscriminator(nn.Module):
    """
    优化后的判别器网络：
    - Spectral Normalization 稳定训练
    - 多层 Conv + LeakyReLU
    - PatchGAN 式局部判别
    """
    def __init__(self, input_channels):
        super().__init__()

        self.model = nn.Sequential(
            # 第1层：Spectral Norm 保护
            nn.utils.spectral_norm(nn.Conv2d(input_channels, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            nn.utils.spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            nn.utils.spectral_norm(nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),

            nn.utils.spectral_norm(nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # PatchGAN 输出：每个 patch 的真假得分
        self.patch_head = nn.utils.spectral_norm(
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )

        # 全局判别头
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        """返回 (patch_scores, global_score)"""
        features = self.model(x)
        patch_scores = torch.sigmoid(self.patch_head(features))
        global_score = torch.sigmoid(self.global_head(features))
        return patch_scores, global_score


class HexGANLoss:
    """
    组合损失函数：
    - Adversarial Loss (BCE)
    - Focal Loss (处理体素类别不平衡)
    - Sparsity Loss (鼓励稀疏性)
    """
    def __init__(self, sparsity_weight=0.01, focal_alpha=0.25, focal_gamma=2.0):
        self.sparsity_weight = sparsity_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def focal_bce(self, pred, target):
        """Focal Binary Cross-Entropy：关注难分类的体素"""
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = self.focal_alpha * (1 - pt) ** self.focal_gamma
        return (focal_weight * bce).mean()

    def sparsity_penalty(self, mask):
        """稀疏性惩罚：激活率越高，惩罚越大"""
        activation_rate = mask.mean()
        return activation_rate

    def generator_loss(self, fake_patches, fake_global, mask, target):
        """生成器损失"""
        adv_loss = self.focal_bce(fake_global, torch.ones_like(fake_global))
        focal_loss = self.focal_bce(mask, target)
        sparse_loss = self.sparsity_penalty(mask)
        return adv_loss + focal_loss + self.sparsity_weight * sparse_loss

    def discriminator_loss(self, real_patches, fake_patches, real_global, fake_global):
        """判别器损失"""
        real_labels = torch.ones_like(real_global)
        fake_labels = torch.zeros_like(fake_global)
        return (F.binary_cross_entropy(real_global, real_labels) +
                F.binary_cross_entropy(fake_global, fake_labels)) / 2


# ─── 完整训练与评估 ─────────────────────────────────────────
if __name__ == "__main__":
    import time as _time

    print("=" * 60)
    print("  Hex-GAN v2.0 — 完整训练与评估")
    print("=" * 60)

    # ── 1. 生成合成训练数据 ──
    print("\n[1] 生成合成体素训练数据...")
    NUM_SAMPLES = 200
    VOXEL_SIZE = 32

    # 模拟 3D 能源网络体素：中心区域高密度，边缘稀疏
    def generate_voxel_data(n, size):
        data = torch.zeros(n, 1, size, size, size)
        targets = torch.zeros(n, 1, size, size)
        for i in range(n):
            # 随机放置 3~8 个"能量簇"
            num_clusters = np.random.randint(3, 9)
            for _ in range(num_clusters):
                cx, cy, cz = np.random.randint(4, size - 4, 3)
                r = np.random.randint(2, 5)
                for x in range(max(0, cx-r), min(size, cx+r)):
                    for y in range(max(0, cy-r), min(size, cy+r)):
                        for z in range(max(0, cz-r), min(size, cz+r)):
                            if (x-cx)**2 + (y-cy)**2 + (z-cz)**2 < r**2:
                                data[i, 0, x, y, z] = 1.0
            # 目标掩码：沿 Z 轴投影后，保留高密度区域
            targets[i, 0] = data[i, 0].mean(dim=2)  # Z 轴均值投影
            targets[i, 0] = (targets[i, 0] > targets[i, 0].mean()).float()
        return data, targets

    import numpy as np
    train_data, train_targets = generate_voxel_data(NUM_SAMPLES, VOXEL_SIZE)
    print(f"    样本数: {NUM_SAMPLES}, 体素尺寸: {VOXEL_SIZE}³")
    print(f"    目标平均激活率: {train_targets.mean().item()*100:.1f}%")

    # ── 2. 初始化模型 ──
    print("\n[2] 初始化模型...")
    gen = HexGANGenerator(input_channels=1, output_channels=1)
    disc = HexGANDiscriminator(input_channels=1)
    criterion = HexGANLoss()

    gen_optimizer = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
    disc_optimizer = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))

    gen_params = sum(p.numel() for p in gen.parameters())
    disc_params = sum(p.numel() for p in disc.parameters())
    print(f"    生成器参数: {gen_params:,}")
    print(f"    判别器参数: {disc_params:,}")

    # ── 3. 训练循环 ──
    print("\n[3] 开始训练...")
    EPOCHS = 30
    BATCH_SIZE = 16
    losses_g, losses_d = [], []

    start_time = _time.time()
    for epoch in range(1, EPOCHS + 1):
        epoch_loss_g, epoch_loss_d = 0, 0
        indices = torch.randperm(NUM_SAMPLES)

        for batch_start in range(0, NUM_SAMPLES, BATCH_SIZE):
            batch_idx = indices[batch_start:batch_start + BATCH_SIZE]
            real_voxels = train_data[batch_idx]
            target_masks = train_targets[batch_idx]

            # --- 训练判别器 ---
            fake_masks = gen(real_voxels)
            real_patches, real_global = disc(target_masks)
            fake_patches, fake_global = disc(fake_masks.detach())
            d_loss = criterion.discriminator_loss(real_patches, fake_patches, real_global, fake_global)

            disc_optimizer.zero_grad()
            d_loss.backward()
            disc_optimizer.step()

            # --- 训练生成器 ---
            fake_masks = gen(real_voxels)
            fake_patches, fake_global = disc(fake_masks)
            g_loss = criterion.generator_loss(fake_patches, fake_global, fake_masks, target_masks)

            gen_optimizer.zero_grad()
            g_loss.backward()
            gen_optimizer.step()

            epoch_loss_g += g_loss.item()
            epoch_loss_d += d_loss.item()

        avg_g = epoch_loss_g / (NUM_SAMPLES // BATCH_SIZE)
        avg_d = epoch_loss_d / (NUM_SAMPLES // BATCH_SIZE)
        losses_g.append(avg_g)
        losses_d.append(avg_d)

        if epoch % 5 == 0 or epoch == 1:
            # 计算当前激活率
            with torch.no_grad():
                sample_mask = gen(train_data[:10])
                act_rate = (sample_mask > 0.5).float().mean().item()
            print(f"    Epoch {epoch:3d}/{EPOCHS} | G_loss: {avg_g:.4f} | D_loss: {avg_d:.4f} | 激活率: {act_rate*100:.1f}%")

    elapsed = _time.time() - start_time
    print(f"    训练完成! 耗时: {elapsed:.1f}s")

    # ── 4. 评估 ──
    print("\n[4] 评估指标:")
    with torch.no_grad():
        test_masks = gen(train_data)
        activation_rate = (test_masks > 0.5).float().mean().item()
        sparsity_saving = 1.0 - activation_rate

        # IoU (与目标掩码的交并比)
        pred_binary = (test_masks > 0.5).float()
        target_binary = (train_targets > 0.5).float().unsqueeze(1)
        # 对齐尺寸
        target_resized = F.interpolate(target_binary, size=pred_binary.shape[-2:], mode='nearest')
        intersection = (pred_binary * target_resized).sum().item()
        union = ((pred_binary + target_resized) > 0).float().sum().item()
        iou = intersection / (union + 1e-8)

        print(f"    激活率:     {activation_rate*100:.2f}%")
        print(f"    渲染节省:   {sparsity_saving*100:.2f}%")
        print(f"    IoU 得分:   {iou:.4f}")
        print(f"    掩码形状:   {test_masks.shape}")
        print(f"    G Loss:     {losses_g[-1]:.4f}")
        print(f"    D Loss:     {losses_d[-1]:.4f}")

    # ── 5. 保存模型 ──
    save_path = os.path.join(os.path.dirname(__file__), '..', 'backend')
    torch.save(gen.state_dict(), os.path.join(save_path, 'hex_gan_generator.pth'))
    torch.save(disc.state_dict(), os.path.join(save_path, 'hex_gan_discriminator.pth'))
    print(f"\n[5] 模型已保存到 backend/ 目录")
    print("\n✓ Hex-GAN v2.0 训练与评估完成。")
