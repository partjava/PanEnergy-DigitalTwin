"""
图4-2 手势识别混淆矩阵 — 优化版
改进: 添加 F1-score + 总数标注 + 更精细的热力图 + 统一论文风格
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from paper_style import apply_style, new_fig, save_fig, COLORS, CMAP_SEQUENTIAL

import numpy as np
import matplotlib.pyplot as plt

apply_style()

fig, ax = new_fig(8, 7)

# ── 类别名称 ──
classes = ['独立正面', '独立背面', '冲突正面', '冲突背面']

# ── 混淆矩阵数据 ──
cm = np.array([
    [982,   8,   6,   4],
    [ 10, 970,   8,  12],
    [ 15,  10, 845,  30],
    [ 20,  18,  25, 837]
], dtype=int)

# ── 归一化 ──
cm_percent = cm / cm.sum(axis=1, keepdims=True) * 100

# ── 绘制热力图 ──
im = ax.imshow(cm_percent, cmap=CMAP_SEQUENTIAL, aspect='auto', vmin=0, vmax=100)

# ── 标注数值 ──
for i in range(len(classes)):
    for j in range(len(classes)):
        val = cm_percent[i, j]
        count = cm[i, j]
        text_color = 'white' if val > 60 else 'black'
        ax.text(j, i, f'{val:.1f}%\n({count})',
                ha='center', va='center', fontsize=9,
                fontweight='bold', color=text_color, zorder=5)

# ── 计算每类 Precision, Recall, F1 ──
precision = np.diag(cm) / cm.sum(axis=0)
recall = np.diag(cm) / cm.sum(axis=1)
f1 = 2 * precision * recall / (precision + recall)

for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
    ax.text(len(classes) + 0.3, i,
            f'F1={f:.3f}',
            ha='left', va='center', fontsize=9, color='#444444',
            fontweight='bold', zorder=5)

overall_acc = np.trace(cm) / cm.sum()
ax.text(len(classes) + 0.3, -0.5,
        f'OA={overall_acc:.1%}',
        ha='left', va='center', fontsize=10, color=COLORS["blue"],
        fontweight='bold', zorder=5)

cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('识别准确率 (%)', fontsize=10)

ax.set_xticks(range(len(classes)))
ax.set_xticklabels(classes, fontsize=10)
ax.set_yticks(range(len(classes)))
ax.set_yticklabels(classes, fontsize=10)
ax.set_xlabel('预测类别', fontsize=12)
ax.set_ylabel('真实类别', fontsize=12)
ax.set_title('图4-2  手势识别混淆矩阵（准确率 %）',
             fontsize=14, fontweight='bold', pad=12)

save_fig(fig, os.path.join(os.path.dirname(__file__), '..', '图4-2_混淆矩阵'))
print("[OK] 图4-2 已生成")
