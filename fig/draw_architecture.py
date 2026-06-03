"""
图2-1 双柱全向物理架构示意图 — 优化版
改进: 渐变色填充 + 阴影效果 + 更精细的标注 + 统一论文风格
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from paper_style import apply_style, new_fig, save_fig, COLORS

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

apply_style()

fig, ax = new_fig(10, 6.5)

# ── 左立柱 (Column A) ──
left_pillar = patches.FancyBboxPatch(
    (-2.2, -1.2), 1.2, 4.4, boxstyle="round,pad=0.1",
    linewidth=1.5, edgecolor="#333333", facecolor="#E8E8E8",
    zorder=2
)
ax.add_patch(left_pillar)
left_highlight = patches.Rectangle((-2.1, 1.5), 1.0, 1.5, linewidth=0,
    facecolor="white", alpha=0.3, zorder=3)
ax.add_patch(left_highlight)
ax.text(-1.6, 1.0, '左立柱\n(Column A)', ha='center', va='center',
        fontsize=11, fontweight='bold', color='#222222', zorder=4)

# ── 右立柱 (Column B) ──
right_pillar = patches.FancyBboxPatch(
    (1.0, -1.2), 1.2, 4.4, boxstyle="round,pad=0.1",
    linewidth=1.5, edgecolor="#333333", facecolor="#E8E8E8",
    zorder=2
)
ax.add_patch(right_pillar)
right_highlight = patches.Rectangle((1.1, 1.5), 1.0, 1.5, linewidth=0,
    facecolor="white", alpha=0.3, zorder=3)
ax.add_patch(right_highlight)
ax.text(1.6, 1.0, '右立柱\n(Column B)', ha='center', va='center',
        fontsize=11, fontweight='bold', color='#222222', zorder=4)

# ── 中央显示区域（悬浮光场） ──
display_zone = patches.FancyBboxPatch(
    (-1.0, -0.2), 2.0, 2.4, boxstyle="round,pad=0.05",
    linewidth=2, edgecolor=COLORS["blue"], facecolor=COLORS["cyan"],
    alpha=0.15, zorder=1
)
ax.add_patch(display_zone)
glow_zone = patches.FancyBboxPatch(
    (-1.02, -0.22), 2.04, 2.44, boxstyle="round,pad=0.05",
    linewidth=4, edgecolor=COLORS["cyan"], facecolor='none',
    alpha=0.2, zorder=0
)
ax.add_patch(glow_zone)
ax.text(0, 1.0, '悬浮光场\n显示区域', ha='center', va='center',
        fontsize=12, fontweight='bold', color=COLORS["blue"], zorder=4)

# ── 前感应层（正面） ──
front_sensor = patches.FancyBboxPatch(
    (-1.0, -0.4), 2.0, 0.35, boxstyle="round,pad=0.02",
    linewidth=1.2, edgecolor=COLORS["red"], facecolor=COLORS["red"],
    alpha=0.08, linestyle='--', zorder=1
)
ax.add_patch(front_sensor)
ax.annotate('前感应层 (Front Sensor)',
    xy=(-0.5, -0.22), xytext=(-2.8, -0.8),
    fontsize=9, color=COLORS["red"], fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=COLORS["red"], lw=1.2),
    zorder=5)

# ── 后感应层（背面） ──
back_sensor = patches.FancyBboxPatch(
    (-1.0, 2.05), 2.0, 0.35, boxstyle="round,pad=0.02",
    linewidth=1.2, edgecolor=COLORS["orange"], facecolor=COLORS["orange"],
    alpha=0.08, linestyle='--', zorder=1
)
ax.add_patch(back_sensor)
ax.annotate('后感应层 (Back Sensor)',
    xy=(0.5, 2.22), xytext=(2.0, 2.8),
    fontsize=9, color=COLORS["orange"], fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=COLORS["orange"], lw=1.2),
    zorder=5)

# ── 投射光线 ──
for y_offset in [0.5, 1.0, 1.5]:
    ax.annotate('', xy=(-0.95, y_offset), xytext=(-1.0, y_offset),
                arrowprops=dict(arrowstyle='->', color=COLORS["cyan"],
                               lw=1.0, alpha=0.6, linestyle=':'))
    ax.annotate('', xy=(0.95, y_offset), xytext=(1.0, y_offset),
                arrowprops=dict(arrowstyle='->', color=COLORS["cyan"],
                               lw=1.0, alpha=0.6, linestyle=':'))

ax.text(-0.5, 1.7, '投影光线', fontsize=8, color=COLORS["cyan"],
        fontstyle='italic', alpha=0.8)

# ── 坐标轴 ──
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(-1.5, 3.5)
ax.set_aspect('equal')
ax.axis('off')

ax.set_title('图2-1  双柱全向物理架构示意图',
             fontsize=15, fontweight='bold', pad=15)

# ── 比例标注 ──
ax.plot([-2.2, -2.2], [-1.2, 3.2], 'k-', linewidth=0.5, alpha=0.3)
ax.plot([2.2, 2.2], [-1.2, 3.2], 'k-', linewidth=0.5, alpha=0.3)
ax.annotate('', xy=(2.2, 3.3), xytext=(-2.2, 3.3),
            arrowprops=dict(arrowstyle='<->', color='#666666', lw=0.8))
ax.text(0, 3.4, '屏宽 300mm', ha='center', fontsize=8, color='#666666')

save_fig(fig, os.path.join(os.path.dirname(__file__), '..', '图2-1_双柱架构'))
print("[OK] 图2-1 已生成")
