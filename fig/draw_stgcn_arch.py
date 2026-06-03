"""
图3-1 ST-GCN网络结构示意图 — 优化版
改进: 专业方块布局 + 维度标注 + 渐变配色 + 统一论文风格
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from paper_style import apply_style, new_fig, save_fig, COLORS

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

apply_style()

fig, ax = new_fig(14, 4)

# ── 模块定义 ──
modules = [
    {'label': '输入层\n骨架序列', 'color': COLORS["blue"],   'w': 1.8, 'dim': '(B,T,N,F)'},
    {'label': 'GCN块\n空间卷积', 'color': COLORS["teal"],   'w': 1.8, 'dim': '(B,T,N,D)'},
    {'label': 'GCN块\n拓扑聚合', 'color': COLORS["teal"],   'w': 1.8, 'dim': '(B,T,N,D)'},
    {'label': 'Conv1D\n时序卷积', 'color': COLORS["cyan"],   'w': 1.8, 'dim': '(B,N,D,T)'},
    {'label': 'Multi-Head\nAttention', 'color': COLORS["orange"], 'w': 2.2, 'dim': '(B,N,D)'},
    {'label': 'Flatten\n展平', 'color': COLORS["grey"],    'w': 1.4, 'dim': '(B,N·D)'},
    {'label': 'FC层\n分类器', 'color': COLORS["magenta"], 'w': 1.6, 'dim': '(B,2)'},
    {'label': '输出\n决策', 'color': COLORS["red"],     'w': 1.4, 'dim': 'σ'},
]

box_height = 1.4
spacing = 2.4
y_center = 0
total_width = len(modules) * spacing
x_start = -total_width / 2 + spacing / 2

# ── 绘制模块 ──
for i, m in enumerate(modules):
    x = x_start + i * spacing
    y = y_center - box_height / 2

    # 阴影
    shadow = patches.FancyBboxPatch(
        (x - m['w'] / 2 + 0.05, y - 0.05), m['w'], box_height,
        boxstyle="round,pad=0.08", linewidth=0,
        facecolor='#000000', alpha=0.1, zorder=1
    )
    ax.add_patch(shadow)

    # 主体
    box = patches.FancyBboxPatch(
        (x - m['w'] / 2, y), m['w'], box_height,
        boxstyle="round,pad=0.08",
        linewidth=1.5, edgecolor=m['color'], facecolor=m['color'],
        alpha=0.15, zorder=2
    )
    ax.add_patch(box)

    # 边框加强
    box_border = patches.FancyBboxPatch(
        (x - m['w'] / 2, y), m['w'], box_height,
        boxstyle="round,pad=0.08",
        linewidth=1.5, edgecolor=m['color'], facecolor='none',
        zorder=3
    )
    ax.add_patch(box_border)

    # 模块名
    ax.text(x, y_center, m['label'], ha='center', va='center',
            fontsize=9, fontweight='bold', color=m['color'], zorder=4)

    # 维度标注（上方）
    ax.text(x, y_center + box_height / 2 + 0.2, m['dim'],
            ha='center', va='bottom', fontsize=7, color='#888888',
            fontstyle='italic', zorder=4)

    # 箭头连接
    if i < len(modules) - 1:
        next_x = x_start + (i + 1) * spacing
        arrow = patches.FancyArrowPatch(
            (x + m['w'] / 2 + 0.05, y_center),
            (next_x - modules[i + 1]['w'] / 2 - 0.05, y_center),
            arrowstyle='->', mutation_scale=12,
            linewidth=1.2, color='#555555', zorder=3
        )
        ax.add_patch(arrow)

# ── 残差连接标注 ──
residual_y = y_center - box_height / 2 - 0.5
for i in [1, 2]:
    x1 = x_start + i * spacing + modules[i]['w'] / 2
    x2 = x_start + (i + 1) * spacing - modules[i + 1]['w'] / 2
    ax.annotate('', xy=(x2, residual_y), xytext=(x1, residual_y),
                arrowprops=dict(arrowstyle='->', color=COLORS["teal"],
                               lw=1.0, linestyle='--', alpha=0.6))

ax.text(x_start + 1.5 * spacing, residual_y - 0.2, '残差连接',
        ha='center', fontsize=8, color=COLORS["teal"], fontstyle='italic')

ax.set_xlim(-total_width / 2 - 1.5, total_width / 2 + 1.5)
ax.set_ylim(-2.5, 2.5)
ax.axis('off')

ax.set_title('图3-1  ST-GCN 时空图卷积网络结构示意图',
             fontsize=15, fontweight='bold', y=1.05)

save_fig(fig, os.path.join(os.path.dirname(__file__), '..', '图3-1_ST-GCN结构'))
print("[OK] 图3-1 已生成")
