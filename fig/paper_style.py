"""
论文插图统一样式配置
所有 draw_*.py 脚本引用此模块以保持一致的学术论文视觉风格。
基于 SciencePlots 理念自定义，适配中文论文排版。
"""

import matplotlib
matplotlib.use('Agg')  # 非交互后端，避免 Qt 冲突
import matplotlib.pyplot as plt
import matplotlib as mpl
from cycler import cycler


# ── 统一色板 (学术蓝橙绿红) ──────────────────────────
COLORS = {
    "blue":    "#0077BB",
    "cyan":    "#33BBEE",
    "teal":    "#009988",
    "orange":  "#EE7733",
    "red":     "#CC3311",
    "magenta": "#EE3377",
    "grey":    "#BBBBBB",
    "black":   "#000000",
}

# 分类色板（用于混淆矩阵等）
PALETTE_4 = [COLORS["blue"], COLORS["cyan"], COLORS["orange"], COLORS["red"]]

# 连续色板（用于渐变、热力图）
CMAP_DIVERGING = "RdBu_r"
CMAP_SEQUENTIAL = "YlOrRd"


def apply_style():
    """应用统一的论文级 matplotlib 样式。"""
    plt.rcParams.update({
        # ── 字体 ──
        "font.family": "sans-serif",
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "WenQuanYi Zen Hei",
                            "Times New Roman", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,

        # ── 坐标轴 ──
        "axes.linewidth": 0.8,
        "axes.edgecolor": COLORS["black"],
        "axes.labelcolor": COLORS["black"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.3,
        "grid.linewidth": 0.4,

        # ── 刻度 ──
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,

        # ── 线条 ──
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "lines.markeredgewidth": 0.8,

        # ── 图例 ──
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#cccccc",
        "legend.borderpad": 0.5,

        # ── 颜色循环 ──
        "axes.prop_cycle": cycler(color=PALETTE_4),

        # ── 负号 ──
        "axes.unicode_minus": False,

        # ── 保存 ──
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.transparent": False,
        "figure.dpi": 150,
        "figure.figsize": (7, 5),       # 默认单栏宽度
        "figure.autolayout": True,
    })


def save_fig(fig, name, show=False):
    """统一的保存函数，自动加 dpi 和 bbox."""
    fig.savefig(f"{name}.png", dpi=300, bbox_inches="tight",
                facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def new_fig(width=7, height=5):
    """创建新画布并返回 (fig, ax)，自动应用统一样式。"""
    apply_style()
    fig, ax = plt.subplots(figsize=(width, height))
    fig.set_facecolor("white")
    return fig, ax
