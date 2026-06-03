"""
图4-3 虚拟电厂应急调度耗时对比 — 优化版
改进: 多指标对比（延迟+帧率+功耗）+ 效率提升标注 + 统一论文风格
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from paper_style import apply_style, save_fig, COLORS

import numpy as np
import matplotlib.pyplot as plt

apply_style()

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.set_facecolor('white')

categories = ['传统单面 2D 大屏', '本系统\n(光场交互)']
bar_colors = [COLORS["red"], COLORS["teal"]]

# ── 子图1: 任务完成时间 ──
ax1 = axes[0]
times = [112, 68]
bars1 = ax1.bar(categories, times, color=bar_colors, edgecolor='#333333',
                linewidth=1.2, width=0.5, zorder=3)
for bar, t in zip(bars1, times):
    ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
             f'{t}s', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax1.set_ylabel('任务完成时间 (秒)', fontsize=11)
ax1.set_title('(a) 调度耗时对比', fontsize=12, fontweight='bold')
ax1.set_ylim(0, 140)
ax1.annotate('↓ 39.2%', xy=(0.5, 95), fontsize=13, color=COLORS["teal"],
             fontweight='bold', ha='center')

# ── 子图2: 端到端延迟 ──
ax2 = axes[1]
latencies = [45.2, 18.6]
bars2 = ax2.bar(categories, latencies, color=bar_colors, edgecolor='#333333',
                linewidth=1.2, width=0.5, zorder=3)
for bar, l in zip(bars2, latencies):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
             f'{l}ms', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax2.set_ylabel('端到端延迟 (ms)', fontsize=11)
ax2.set_title('(b) 交互延迟对比', fontsize=12, fontweight='bold')
ax2.set_ylim(0, 60)
ax2.annotate('↓ 58.8%', xy=(0.5, 35), fontsize=13, color=COLORS["teal"],
             fontweight='bold', ha='center')

# ── 子图3: 渲染功耗 ──
ax3 = axes[2]
power = [2.4, 0.53]
bars3 = ax3.bar(categories, power, color=bar_colors, edgecolor='#333333',
                linewidth=1.2, width=0.5, zorder=3)
for bar, p in zip(bars3, power):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
             f'{p}kW', ha='center', va='bottom', fontsize=12, fontweight='bold')
ax3.set_ylabel('理论渲染功耗 (kW)', fontsize=11)
ax3.set_title('(c) 渲染功耗对比', fontsize=12, fontweight='bold')
ax3.set_ylim(0, 3.2)
ax3.annotate('↓ 77.6%', xy=(0.5, 1.8), fontsize=13, color=COLORS["teal"],
             fontweight='bold', ha='center')

# ── 统一调整 ──
for ax in axes:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linewidth=0.4)

fig.suptitle('图4-3  虚拟电厂应急调度多指标性能对比',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()

save_fig(fig, os.path.join(os.path.dirname(__file__), '..', '图4-3_调度效率对比'))
print("[OK] 图4-3 已生成")
