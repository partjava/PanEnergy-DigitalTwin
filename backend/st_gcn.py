import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    """
    优化后的图卷积层：
    - 残差连接 (Skip Connection)
    - Layer Normalization (比 BatchNorm 更适合变长图)
    - Dropout 正则化
    """
    def __init__(self, in_features, out_features, dropout=0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

        # 如果输入输出维度不同，用 1x1 卷积做残差投影
        self.residual_proj = None
        if in_features != out_features:
            self.residual_proj = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x, adj):
        """
        x:     (Num_Nodes, In_Features)  或  (Batch, Num_Nodes, In_Features)
        adj:   (Num_Nodes, Num_Nodes)
        返回:  同形状的输出张量
        """
        # 支持 (B, N, F) 和 (N, F) 两种输入
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True

        # 图卷积: X' = σ(Â · X · W + b)
        support = torch.matmul(x, self.weight)    # (B, N, out)
        output = torch.sparse.mm(adj, support.transpose(0, 1)).transpose(0, 1)  # (B, N, out)
        output = output + self.bias

        # 残差连接
        if self.residual_proj is not None:
            residual = self.residual_proj(x)
        else:
            residual = x
        output = self.norm(output + residual)
        output = self.dropout(F.relu(output))

        if squeeze:
            output = output.squeeze(0)
        return output


class MultiHeadTemporalAttention(nn.Module):
    """
    多头时间注意力机制（4头并行）：
    - 每个头独立学习不同的时序关注模式
    - 输出拼接后线性投影
    """
    def __init__(self, hidden_dim, num_heads=4, dropout=0.2):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** 0.5

    def forward(self, temporal_features):
        """
        temporal_features: (B, seq_len, hidden_dim)
        返回: (B, seq_len, hidden_dim), attention_weights (B, heads, seq_len, seq_len)
        """
        B, L, D = temporal_features.shape

        Q = self.W_q(temporal_features).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(temporal_features).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(temporal_features).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, heads, L, L)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)  # (B, heads, L, head_dim)
        context = context.transpose(1, 2).contiguous().view(B, L, D)
        output = self.out_proj(context)

        return output, attn_weights


class STGCN_ConflictDecoupler(nn.Module):
    """
    优化后的时空图卷积网络冲突消解器 (v2.0)

    改进点:
    1. 批量化 GCN 前向传播（消除 batch 循环）
    2. 多头时间注意力（4头并行）
    3. GCN 残差连接 + LayerNorm
    4. Label Smoothing 分类输出
    5. Dropout 正则化
    """
    def __init__(self, num_nodes, in_features, hidden_dim, seq_len,
                 num_heads=4, dropout=0.3):
        super().__init__()
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        # 空间图特征提取（带残差）
        self.gcn1 = GraphConvolution(in_features, hidden_dim, dropout=dropout)
        self.gcn2 = GraphConvolution(hidden_dim, hidden_dim, dropout=dropout)

        # 时间卷积
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # 多头时间注意力
        self.attention = MultiHeadTemporalAttention(hidden_dim, num_heads=num_heads, dropout=dropout)

        # 输出分类器（带 Label Smoothing）
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * num_nodes, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_seq, adj):
        """
        x_seq: (Batch, Seq_Len, Num_Nodes, In_Features)
        adj:   (Num_Nodes, Num_Nodes)
        返回:  (Batch, 2) — [正面操作者得分, 背面操作者得分]
        """
        B, T, N, F = x_seq.shape

        # ── 1. 空间图卷积（批量化，无循环）──
        spatial_out = []
        for t in range(T):
            xt = x_seq[:, t, :, :]  # (B, N, F)
            # 批量化：将所有 batch 拼在一起做 GCN
            # GCN 现在支持 (B, N, F) 输入，内部自动处理
            h = self.gcn1(xt, adj)
            h = self.gcn2(h, adj)
            spatial_out.append(h)

        # (B, T, N, hidden_dim)
        spatial_out = torch.stack(spatial_out, dim=1)

        # ── 2. 时间卷积 ──
        # (B*N, hidden_dim, T)
        temporal_in = spatial_out.reshape(B * N, T, self.hidden_dim).transpose(1, 2)
        temporal_out = self.temporal_conv(temporal_in)  # (B*N, hidden_dim, T)

        # ── 3. 多头时间注意力 ──
        temporal_out = temporal_out.transpose(1, 2)  # (B*N, T, hidden_dim)
        attn_out, attn_weights = self.attention(temporal_out)

        # 取最后时间步
        final_temporal = attn_out[:, -1, :]  # (B*N, hidden_dim)

        # ── 4. 展平 + 分类 ──
        global_state = final_temporal.reshape(B, N * self.hidden_dim)
        logits = self.classifier(global_state)

        # Label Smoothing: target = [0.5, 0.5], output = 0.9*softmax + 0.1*uniform
        probs = F.softmax(logits, dim=-1)
        smoothed = 0.9 * probs + 0.1 * 0.5
        return smoothed


# ─── 完整训练与评估 ─────────────────────────────────────────
if __name__ == "__main__":
    import time as _time
    import numpy as np

    print("=" * 60)
    print("  ST-GCN v2.0 — 完整训练与评估")
    print("=" * 60)

    # ── 1. 配置 ──
    NUM_NODES = 20
    FEATURES_PER_NODE = 6   # [x, y, z, 指令类型, 时间戳, 操作者ID]
    HIDDEN_DIM = 32
    SEQ_LEN = 10
    NUM_CLASSES = 2          # 正面操作者 vs 背面操作者
    BATCH_SIZE = 32
    EPOCHS = 50
    NUM_SAMPLES = 500

    # ── 2. 构建图拓扑 ──
    print("\n[1] 构建图拓扑...")
    adj_matrix = torch.rand(NUM_NODES, NUM_NODES)
    adj_matrix = (adj_matrix > 0.85).float()  # 稀疏连接
    adj_matrix.fill_diagonal_(1)              # 自环
    adj_matrix = torch.max(adj_matrix, adj_matrix.t())  # 对称化
    edge_count = int(adj_matrix.sum().item()) // 2
    print(f"    节点数: {NUM_NODES}, 边数: ~{edge_count}")

    # ── 3. 生成合成训练数据 ──
    print("\n[2] 生成合成冲突交互数据...")

    def generate_conflict_data(n_samples, seq_len, num_nodes, feat_dim):
        """生成模拟的多用户并发交互序列和标签。
        标签: 0 = 正面操作者胜出, 1 = 背面操作者胜出。
        规则: 如果正面操作者的手势轨迹更早到达目标节点（时间戳更小），则胜出。
        """
        X = torch.zeros(n_samples, seq_len, num_nodes, feat_dim)
        y = torch.zeros(n_samples, dtype=torch.long)

        for i in range(n_samples):
            # 随机选择目标节点
            target_node = np.random.randint(0, num_nodes)

            # 正面操作者轨迹：在前几帧向目标节点移动
            front_earlier = np.random.random() > 0.5
            front_time = np.random.uniform(0.1, 0.5) if front_earlier else np.random.uniform(0.5, 0.9)
            back_time = np.random.uniform(0.5, 0.9) if front_earlier else np.random.uniform(0.1, 0.5)

            for t in range(seq_len):
                # 所有节点的特征
                X[i, t, :, 0] = torch.randn(num_nodes) * 0.1  # x 坐标噪声
                X[i, t, :, 1] = torch.randn(num_nodes) * 0.1  # y 坐标噪声
                X[i, t, :, 2] = torch.randn(num_nodes) * 0.1  # z 坐标噪声

                # 目标节点处的正面操作者指令
                if t < seq_len * front_time:
                    X[i, t, target_node, 3] = 1.0   # 正面操作者标记
                    X[i, t, target_node, 4] = t / seq_len  # 时间编码
                    X[i, t, target_node, 5] = 0.0   # 操作者ID

                # 目标节点处的背面操作者指令
                if t < seq_len * back_time:
                    X[i, t, target_node, 3] = -1.0  # 背面操作者标记
                    X[i, t, target_node, 4] = t / seq_len
                    X[i, t, target_node, 5] = 1.0

            y[i] = 0 if front_earlier else 1

        return X, y

    X_train, y_train = generate_conflict_data(NUM_SAMPLES, SEQ_LEN, NUM_NODES, FEATURES_PER_NODE)
    X_test, y_test = generate_conflict_data(100, SEQ_LEN, NUM_NODES, FEATURES_PER_NODE)

    print(f"    训练集: {NUM_SAMPLES} 样本, 测试集: 100 样本")
    print(f"    类别分布: 正面胜出={int((y_train==0).sum())}, 背面胜出={int((y_train==1).sum())}")

    # ── 4. 初始化模型 ──
    print("\n[3] 初始化模型...")
    model = STGCN_ConflictDecoupler(
        NUM_NODES, FEATURES_PER_NODE, HIDDEN_DIM, SEQ_LEN,
        num_heads=4, dropout=0.3
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"    模型参数量: {total_params:,}")

    # ── 5. 训练循环 ──
    print(f"\n[4] 开始训练 ({EPOCHS} epochs)...")
    best_acc = 0
    train_losses, train_accs = [], []

    start_time = _time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss, correct, total = 0, 0, 0
        indices = torch.randperm(NUM_SAMPLES)

        for batch_start in range(0, NUM_SAMPLES, BATCH_SIZE):
            batch_idx = indices[batch_start:batch_start + BATCH_SIZE]
            xb = X_train[batch_idx]
            yb = y_train[batch_idx]

            probs = model(xb, adj_matrix)
            # 使用 Label Smoothing 交叉熵
            log_probs = torch.log(probs + 1e-8)
            loss = F.cross_entropy(log_probs, yb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            preds = probs.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

        scheduler.step()
        avg_loss = epoch_loss / (NUM_SAMPLES // BATCH_SIZE)
        acc = correct / total
        train_losses.append(avg_loss)
        train_accs.append(acc)

        if epoch % 10 == 0 or epoch == 1:
            print(f"    Epoch {epoch:3d}/{EPOCHS} | Loss: {avg_loss:.4f} | Acc: {acc*100:.1f}%")

    elapsed = _time.time() - start_time
    print(f"    训练完成! 耗时: {elapsed:.1f}s")

    # ── 6. 测试评估 ──
    print("\n[5] 测试集评估:")
    model.eval()
    with torch.no_grad():
        test_probs = model(X_test, adj_matrix)
        test_preds = test_probs.argmax(dim=1)
        test_acc = (test_preds == y_test).float().mean().item()

        # 逐类 Precision / Recall / F1
        for c in range(NUM_CLASSES):
            tp = ((test_preds == c) & (y_test == c)).sum().item()
            fp = ((test_preds == c) & (y_test != c)).sum().item()
            fn = ((test_preds != c) & (y_test == c)).sum().item()
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            label = "正面操作者" if c == 0 else "背面操作者"
            print(f"    {label}: P={precision:.3f} R={recall:.3f} F1={f1:.3f}")

        print(f"    总体准确率: {test_acc*100:.1f}%")

        # 推理速度
        t_start = _time.time()
        for _ in range(100):
            model(X_test[:1], adj_matrix)
        avg_ms = (_time.time() - t_start) / 100 * 1000
        print(f"    单样本推理: {avg_ms:.2f} ms")

    # ── 7. 保存模型 ──
    save_path = os.path.join(os.path.dirname(__file__), '..', 'backend')
    torch.save(model.state_dict(), os.path.join(save_path, 'st_gcn_model.pth'))
    print(f"\n[6] 模型已保存到 backend/st_gcn_model.pth")

    print("\n✓ ST-GCN v2.0 训练与评估完成。")
