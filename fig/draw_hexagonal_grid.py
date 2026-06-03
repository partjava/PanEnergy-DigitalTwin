"""
图2-2 六边形体素网格示意图 — 优化版
改进: 颜色编码 + 图例 + 清晰基矢标注 + 统一论文风格
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from paper_style import apply_style, new_fig, save_fig, COLORS

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon
from matplotlib.lines import Line2D

apply_style()

fig, ax = new_fig(9, 9)

# ── 参数 ──
r = 1.0
v1 = np.array([r, 0])
v2 = np.array([r / 2, r * np.sqrt(3) / 2])

# ── 生成网格 ──
i_max, j_max = 4, 4
centers = []
for i in range(-i_max, i_max + 1):
    for j in range(-j_max, j_max + 1):
        centers.append(i * v1 + j * v2)
centers = np.array(centers)

# ── 绘制六边形格子（距离中心越远越淡） ──
distances = np.sqrt(centers[:, 0]**2 + centers[:, 1]**2)
max_dist = distances.max()

for center, dist in zip(centers, distances):
    alpha = 0.9 - 0.5 * (dist / max_dist)
    hexagon = RegularPolygon(
        center, numVertices=6, radius=r / np.sqrt(3),
        orientation=np.pi / 6,
        edgecolor=COLORS["blue"], facecolor=COLORS["cyan"],
        linewidth=0.8, alpha=alpha * 0.3, zorder=1
    )
    ax.add_patch(hexagon)
    hexagon_border = RegularPolygon(
        center, numVertices=6, radius=r / np.sqrt(3),
        orientation=np.pi / 6,
        edgecolor=COLORS["blue"], facecolor='none',
        linewidth=0.8, alpha=alpha, zorder=2
    )
    ax.add_patch(hexagon_border)

# ── 中心点标记 ──
ax.scatter(centers[:, 0], centers[:, 1], s=12, c=COLORS["red"],
           zorder=5, edgecolors='white', linewidths=0.5, label='体素中心')

# ── 基矢标注 ──
origin = np.array([0, 0])
ax.annotate('', xy=(v1[0], v1[1]), xytext=(origin[0], origin[1]),
            arrowprops=dict(arrowstyle='->', color=COLORS["teal"],
                           lw=2.5, mutation_scale=15))
ax.text(v1[0] / 2 + 0.05, v1[1] / 2 - 0.25, r'$\vec{v}_1$',
        fontsize=16, color=COLORS["teal"], fontweight='bold')
ax.annotate('', xy=(v2[0], v2[1]), xytext=(origin[0], origin[1]),
            arrowprops=dict(arrowstyle='->', color=COLORS["teal"],
                           lw=2.5, mutation_scale=15))
ax.text(v2[0] - 0.35, v2[1] / 2 + 0.1, r'$\vec{v}_2$',
        fontsize=16, color=COLORS["teal"], fontweight='bold')

# ── 体素间距标注 ──
ax.plot([0, r], [0, 0], 'k--', linewidth=1.2, alpha=0.5)
ax.text(r / 2, -0.35, r'$r = 5\,\mathrm{mm}$', fontsize=11,
        ha='center', color='#444444')

# ── 图例 ──
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS["red"],
           markersize=7, label='体素中心点'),
    Line2D([0], [0], color=COLORS["blue"], linewidth=1, label='六边形边界'),
    Line2D([0], [0], color=COLORS["teal"], linewidth=2, label=r'基矢 $\vec{v}_1, \vec{v}_2$'),
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

ax.set_aspect('equal')
ax.set_xlim(-5.5, 5.5)
ax.set_ylim(-5.5, 5.5)
ax.set_xlabel('x (mm)', fontsize=12)
ax.set_ylabel('y (mm)', fontsize=12)
ax.set_title('图2-2  六边形体素网格示意图（蜂窝结构）',
             fontsize=15, fontweight='bold', pad=15)

save_fig(fig, os.path.join(os.path.dirname(__file__), '..', '图2-2_六边形体素网格'))
print("[OK] 图2-2 已生成")
