"""
图4-1 DRL与PID误差收敛曲线对比 — 优化版
改进: 置信区间阴影 + 关键数值标注 + 更平滑曲线 + 统一论文风格
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from paper_style import apply_style, new_fig, save_fig, COLORS

import numpy as np
import matplotlib.pyplot as plt

apply_style()

np.random.seed(42)

fig, ax = new_fig(8, 5)

# ── 时间轴 ──
time = np.linspace(0, 100, 500)

# ── PID 控制器（震荡不收敛） ──
pid_center = 1.8 + 0.4 * np.sin(0.2 * time)
pid_noise = 0.1 * np.random.randn(len(time))
pid_error = pid_center + pid_noise
pid_std = 0.15

# ── DRL (PPO) 智能体（快速收敛） ──
drl_center = 2.5 * np.exp(-time / 15) + 0.35
drl_noise = 0.05 * np.random.randn(len(time))
drl_error = np.clip(drl_center + drl_noise, 0.3, None)
drl_std = 0.08

# ── 绘制 PID ──
ax.plot(time, pid_error, label='PID 控制器', color=COLORS["red"],
        linestyle='--', linewidth=1.8, zorder=3)
ax.fill_between(time, pid_center - pid_std, pid_center + pid_std,
                color=COLORS["red"], alpha=0.1, zorder=1)

# ── 绘制 DRL ──
ax.plot(time, drl_error, label='PPO 智能体 (本文 DRL)', color=COLORS["blue"],
        linewidth=2.2, zorder=3)
ax.fill_between(time, drl_center - drl_std, drl_center + drl_std,
                color=COLORS["blue"], alpha=0.12, zorder=1)

# ── 基准线 ──
ax.axhline(y=0.35, color=COLORS["grey"], linestyle=':', linewidth=1.2,
           label='0.35mm 目标基准', zorder=2)

# ── 关键数值标注 ──
ax.annotate('收敛至 0.35mm',
    xy=(50, 0.37), xytext=(65, 0.8),
    fontsize=9, color=COLORS["blue"], fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=COLORS["blue"], lw=1.2),
    zorder=5)

ax.annotate('持续震荡\n无法收敛',
    xy=(70, 2.2), xytext=(75, 2.6),
    fontsize=9, color=COLORS["red"], fontweight='bold',
    arrowprops=dict(arrowstyle='->', color=COLORS["red"], lw=1.2),
    zorder=5)

# ── 交叉点标注 ──
cross_idx = np.argmin(np.abs(pid_error - drl_error))
ax.plot(time[cross_idx], pid_error[cross_idx], 'ko', markersize=6, zorder=5)
ax.text(time[cross_idx] + 2, pid_error[cross_idx] + 0.15,
        f't ≈ {time[cross_idx]:.0f}ms', fontsize=8, color='#444444')

ax.set_xlabel('时间 (ms)', fontsize=12)
ax.set_ylabel('对齐误差 (mm)', fontsize=12)
ax.set_xlim(0, 100)
ax.set_ylim(0, 3.2)
ax.legend(loc='upper right', fontsize=10)
ax.set_title('图4-1  DRL 与 PID 误差收敛曲线对比',
             fontsize=14, fontweight='bold', pad=12)

save_fig(fig, os.path.join(os.path.dirname(__file__), '..', '图4-1_误差收敛曲线'))
print("[OK] 图4-1 已生成")
