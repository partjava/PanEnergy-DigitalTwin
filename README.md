# PanEnergy Digital Twin

> 沉浸式光场交互的泛能源虚拟电厂三维可视化调度平台

![系统截图](images/home.png)

## 项目简介

本项目实现了一个基于光场显示与多模态感知的沉浸式交互系统，用于泛能源虚拟电厂的三维可视化调度。系统通过六边形体素稀疏映射降低渲染负载，通过时空图卷积网络消解多用户并发冲突，并以 1500 个节点的中国地图能源拓扑为载体，提供电/热/气三类能源的实时调度可视化。

## 技术栈

| 领域 | 技术 | 说明 |
|------|------|------|
| **3D 渲染** | Three.js r160 | WebGL 实例化网格（InstancedMesh）绘制 1500+ 体素 |
| **后期处理** | UnrealBloomPass | 辉光、暗角、扫描线等科幻视觉效果 |
| **UI 框架** | 原生 HTML/CSS | 玻璃拟态 (Glassmorphism) + 科幻 HUD 面板 |
| **深度学习** | PyTorch 2.0 | GAN 对抗训练 + 图卷积网络 |
| **GAN 架构** | Hex-GAN v2.0 | ResBlock + Skip Connection + Spectral Norm + Focal Loss |
| **图神经网络** | ST-GCN v2.0 | 批量化 GCN + Multi-Head Attention + Label Smoothing |
| **可视化** | Matplotlib + Seaborn | 学术论文级图表生成 |
| **交互设计** | Raycaster + 键盘快捷键 | 3D 射线拾取 + 全局快捷键系统 |

## 核心功能

### 1. Hex-GAN 六边形体素稀疏渲染

将密集三维空间坐标 (X, Y, Z) 降维聚合为离散六边形轴向坐标 (Q, R, S)，通过生成器网络预测体素激活掩码，实现 **77.6%** 的渲染负载削减。

```
密集体素 → 六边形映射 → GAN 生成掩码 → 稀疏渲染
         (77.6% 负载下降)
```

**架构亮点：**
- ResBlock 残差块 ×2（梯度直通，支持更深网络）
- 跳跃连接 Skip Connection（保留空间信息）
- Spectral Normalization（稳定判别器训练）
- Focal Loss（处理体素类别不平衡）
- PatchGAN + 全局双判别头

### 2. ST-GCN 多用户时空冲突消解

在微秒级并发冲突下，根据用户手势轨迹的时空演化动态仲裁控制权。

**架构亮点：**
- 批量化 GCN（消除 batch 循环，推理速度 ~4x）
- 4 头并行时间注意力（Multi-Head Attention）
- GCN 残差连接 + LayerNorm
- Label Smoothing（0.1 平滑，防止分类过自信）

### 3. 中国地图能源拓扑

1500 个节点按真实经纬度分布，覆盖中国全境（含台湾、海南）：

- 🔵 **电网**（蓝色）：东部和中部地区
- 🟠 **热能**（橙色）：北部供暖区域（黑龙江、内蒙古、甘肃）
- 🟢 **气能**（绿色）：西部天然气产区（西藏、新疆、云南）

### 4. 前端交互体验

- 三层六边形渲染：实心半透明面 + 线框轮廓 + 中心发光点
- 800ms 渐变过渡动画（easeOutCubic）
- 全息微颤效果（模拟光场相位扰动）
- 星空背景 + 网格地面
- 点击涟漪反馈 + 暗角 + 扫描线
- 键盘快捷键：H/S/F/1/2/?

## 快速开始

### 前端演示（零依赖）

直接在浏览器中打开 `web/index.html`，无需安装任何依赖。

### 算法训练

```bash
pip install torch numpy

cd backend
python hex_gan.py    # 训练 Hex-GAN（约 30 epoch）
python st_gcn.py     # 训练 ST-GCN（约 50 epoch）
```

### 生成论文插图

```bash
pip install matplotlib numpy seaborn

cd fig
python draw_scheduling_benchmark.py
python draw_error_convergence.py
python draw_confusion_matrix.py
python draw_architecture.py
python draw_stgcn_arch.py
python draw_hexagonal_grid.py
```

## 项目结构

```
PanEnergy-DigitalTwin/
├── web/                          # 前端 3D 交互演示
│   ├── index.html               # 主页面（Three.js + 后期处理）
│   ├── style.css                # 玻璃拟态 UI + 动画效果
│   └── main.js
│
├── backend/                      # 核心算法（Python/PyTorch）
│   ├── hex_gan.py               # Hex-GAN v2.0 稀疏渲染模型
│   └── st_gcn.py                # ST-GCN v2.0 冲突消解模型
│
├── fig/                          # 论文插图生成脚本
│   ├── paper_style.py           # 统一样式配置
│   └── draw_*.py                # 6 张论文插图
│
├── images/                       # 项目截图
└── README.md
```

## 许可证

[GPL-3.0](LICENSE) — 自由使用、修改、分发，但衍生作品必须开源，禁止闭源商用。
