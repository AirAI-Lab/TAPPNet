# RONet V13 设计文档 — Adaptive Modality-Aware 自适应模态感知网络

## 一、研究背景与动机

### 1.1 问题定义

DroneVehicle 数据集包含 RGB + 红外（IR）双模态无人机航拍图像。与此前仅关注 "双模态如何融合" 不同，V13 的核心洞察是：

> **不同场景下，两个模态携带的"有用信息量"是动态变化的。**

| 场景 | RGB 信息强度 | IR 信息强度 | 最优融合策略 |
|------|-------------|------------|-------------|
| 白天、低温环境 | **强** — 纹理清晰、颜色丰富 | 弱 — 热信号与背景接近 | 偏重 RGB |
| 夜间 | 弱 — 可见光不足 | **强** — 热车辆轮廓清晰 | 偏重 IR |
| 高温白天（如夏季午后） | 中 — 有纹理但对比度下降 | 中 — IR 背景噪声增大 | 互补融合 |
| 黄昏/黎明过渡期 | 中 — 光线不均匀 | 中 — 热信号渐变 | 平衡融合 |

V12 使用固定权重的 `EnhancedModalGate` 进行融合，无法适应上述变化。V13 提出 **Modality Quality Assessment（模态质量评估）** 机制，让网络自主判断 "当前样本中哪个模态更有用"，并据此动态调整融合路径。

### 1.2 核心创新

| 模块 | 缩写 | 功能 | 与 V12 的关系 |
|------|------|------|--------------|
| **模态质量评估器** | **MQA** | 评估 RGB/IR 各自的信息密度，输出主导权重 + 互补分数 | **新增** |
| **自适应模态融合** | **AMF** | 三路径路由：主导路径 + 互补路径 + 平衡路径 | 替代 V12 的 `EnhancedModalGate` |
| **增强模态分支** | **EMB** | 更深的单模态特征提取器（带 GSE），为质量评估提供更丰富的判据 | 替代 V12 的 `LightModalBranch` |
| **质量感知解码器** | **QAD** | Skip-attention 接收质量分数，动态调节跳跃连接权重 | 增强 V12 的 `AttDecoderBlock` |
| Main4ChBackbone | — | 4通道主干 | 与 V12 相同 |
| GSE_V2 | — | 通用形状编码器 | 与 V12 相同 |
| ViewAngleEncoder | — | 无人机视角编码 | 与 V12 相同 |
| AdaptiveRefinementHead | — | 自适应精炼头 | 与 V12 相同 |

---

## 二、整体架构

### 2.1 数据流概览

```
Input [B, 4, H, W]  (RGB 3ch + IR 1ch)
  │
  ├── Main4ChBackbone ──────────────────────────── c2(64)  c3(128)  c4(256)  c5(512)
  │
  ├── EnhancedModalBranch(RGB) ─────────────────── rgb_c2(64)  rgb_c3(128)  rgb_c4(256)
  ├── EnhancedModalBranch(IR)  ─────────────────── ir_c2(64)   ir_c3(128)   ir_c4(256)
  │
  ├── ModalityQualityAssessor(rgb_c3, ir_c3) ──→  alpha(RGB权重)  beta(IR权重)  comp(互补分数)
  │
  ├── AdaptiveModalFusion(rgb_c2, ir_c2, α, β, δ) ──→ fused_c2 ──→ c2 += fused_c2
  ├── AdaptiveModalFusion(rgb_c3, ir_c3, α, β, δ) ──→ fused_c3 ──→ c3 += fused_c3
  │
  ├── ViewAngleEncoder(c2) ──→ c2'
  ├── ViewAngleEncoder(c3) ──→ c3'
  │
  ├── GSE_V2(c2')  GSE_V2(c3')  GSE_V2(c4)  GSE_V2(c5)
  │
  ├── QualityAwareDecoder:
  │     d5 = Dec(c5, c4, α, β)
  │     d4 = Dec(d5, c3', α, β)
  │     d3 = Dec(d4, c2', α, β)
  │
  ├── BuRefine(d3) → CoarseLogits
  │
  └── AdaptiveRefinementHead(c2', CoarseLogits) → MainOutput [B, 2, H, W]
                                                → AuxOutput  [B, 2, H, W]  (训练时)
```

### 2.2 与 V12 的逐层对比

```
V12 数据流:
  Main4ChBackbone → c2,c3,c4,c5
  LightModalBranch(rgb) → rgb_c2,c3   ← 浅层，仅2层
  LightModalBranch(ir)  → ir_c2,c3
  EnhancedModalGate(rgb, ir) → fused  ← 固定权重门控
  c2 += fused;  c3 += fused
  ViewAngle → GSE → AttDecoder(c5,c4) → AttDecoder(d5,c3) → AttDecoder(d4,c2)
  → RefineHead → output

V13 数据流（变化标注）:
  Main4ChBackbone → c2,c3,c4,c5                                    [不变]
  EnhancedModalBranch(rgb) → rgb_c2,c3,c4   ← 更深 + GSE           [升级]
  EnhancedModalBranch(ir)  → ir_c2,c3,c4                            [升级]
  ModalityQualityAssessor(rgb_c3, ir_c3) → α,β,δ                  [新增]
  AdaptiveModalFusion(rgb_c2, ir_c2, α,β,δ) → fused_c2           [替代Gate]
  AdaptiveModalFusion(rgb_c3, ir_c3, α,β,δ) → fused_c3           [替代Gate]
  c2 += fused_c2;  c3 += fused_c3                                  [同构但输入不同]
  ViewAngle → GSE → QualityAwareDecoder(c5,c4,α,β)                [增强]
               → QualityAwareDecoder(d5,c3,α,β)                   [增强]
               → QualityAwareDecoder(d4,c2,α,β)                   [增强]
  → RefineHead → output                                             [不变]
```

---

## 三、新增模块详细设计

### 3.1 ModalityQualityAssessor (MQA) — 模态质量评估器

#### 3.1.1 设计动机

网络需要一种轻量且可学习的方式来判断 "RGB 和 IR 哪个更有用"。我们从两个互补的统计维度提取质量信号：

1. **梯度能量（Gradient Energy）**：衡量特征的空间结构密度。高梯度 = 锐利边缘 = 更多有用信息
2. **激活统计（Activation Statistics）**：通道级均值和方差，衡量信号强度和多样性

这两个维度可以有效区分：
- 夜间 IR：梯度能量高（车辆热轮廓锐利），方差大（热信号与冷背景对比强）
- 夜间 RGB：梯度能量低（图像暗淡），方差小（像素值集中在暗区）
- 白天 RGB：梯度能量高（纹理丰富），方差大

#### 3.1.2 架构设计

```
输入: rgb_feat [B, 128, H, W],  ir_feat [B, 128, H, W]
  │
  ├── 梯度能量提取 ────────────────────────────────
  │    grad_conv (depthwise 3×3, groups=128)
  │      → |grad_conv(rgb)|.mean(C) → rgb_grad [B,1,H,W]
  │      → adaptive_avg_pool2d → rgb_energy [B,1,1,1]
  │      → 同理得到 ir_energy [B,1,1,1]
  │
  ├── 激活统计提取 ─────────────────────────────────
  │    rgb_mean = rgb.mean(H,W)   rgb_var = rgb.var(H,W)
  │    → cat([rgb_mean, rgb_var]) → [B, 2C, 1, 1]
  │    → stat_proj (1×1 conv + BN + ReLU6) → [B, C, 1, 1]
  │    → .mean(C) → rgb_stat_feat [B, C]
  │    → 同理得到 ir_stat_feat [B, C]
  │
  ├── 质量评分 MLP ─────────────────────────────────
  │    quality_signals = cat([
  │        rgb_stat_feat,   ir_stat_feat,       # [B, 2C]
  │        rgb_energy,      ir_energy           # [B, 2]
  │    ])  →  [B, 2C+2]
  │    MLP: Linear(2C+2 → C//2) → ReLU → Linear(C//2 → 3)
  │    → scores [B, 3]
  │
  ├── 模态主导度（Softmax）────────────────────────
  │    scores[:, :2] → softmax → dominance [B, 2]
  │    alpha = dominance[:, 0] → [B, 1, 1, 1]   (RGB 主导权重)
  │    beta  = dominance[:, 1] → [B, 1, 1, 1]   (IR 主导权重)
  │
  └── 互补分数（Sigmoid）──────────────────────────
       comp = sigmoid(scores[:, 2]) → [B, 1, 1, 1]
```

#### 3.1.3 输出语义

| 输出 | 形状 | 范围 | 含义 |
|------|------|------|------|
| alpha | [B, 1, 1, 1] | (0, 1) | RGB 模态的主导权重（越高 = RGB 越有用） |
| beta | [B, 1, 1, 1] | (0, 1) | IR 模态的主导权重（越高 = IR 越有用） |
| comp | [B, 1, 1, 1] | (0, 1) | 互补性分数（越高 = 两个模态各提供独特信息） |

**约束关系**：alpha + beta = 1（由 softmax 保证）。因此 alpha > 0.5 表示 RGB 主导，beta > 0.5 表示 IR 主导。

#### 3.1.4 可视化示例

```
场景 1: 夜间 + 停车场
  alpha=0.32, beta=0.68, comp=0.45
  → IR 主导（夜间热信号强），互补性中等

场景 2: 白天 + 高速公路
  alpha=0.71, beta=0.29, comp=0.62
  → RGB 主导（白天纹理清晰），互补性高（IR 提供额外热线索）

场景 3: 黄昏 + 城市街道
  alpha=0.51, beta=0.49, comp=0.73
  → 近似平衡，互补性很高（两个模态各提供独特信息）
```

---

### 3.2 AdaptiveModalFusion (AMF) — 自适应模态融合

#### 3.2.1 设计动机

V12 的 `EnhancedModalGate` 使用固定学习的 1×1 Conv 门控融合 RGB 和 IR，对所有样本施加相同策略。V13 的 AMF 根据 MQA 输出的 alpha/beta/comp 动态路由特征到三条并行路径：

| 路径 | 目标 | 何时激活 |
|------|------|---------|
| Primary | 强调主导模态 | 始终激活，权重 = alpha + beta |
| Complementary | 捕获各模态独有的信息 | comp 高时激活 |
| Balanced | 稳健的等权融合后备 | comp 低时（两个模态都很强/都很弱） |

#### 3.2.2 架构设计

```
输入: rgb_feat [B,C,H,W], ir_feat [B,C,H,W], alpha, beta, comp
  │
  ├── 路径1: Primary（主导路径）─────────────────────
  │    primary_rgb = rgb * alpha + ir * (1-alpha) * 0.2
  │    primary_ir  = ir * beta  + rgb * (1-beta)  * 0.2
  │    primary = PrimaryConv(primary_rgb + primary_ir)
  │    → 强调主导模态，次要模态保留 20% 残差
  │
  ├── 路径2: Complementary（互补路径）───────────────
  │    diff = |rgb - ir|     ← 各模态独有信息的差值
  │    summ = (rgb + ir) / 2 ← 共享信息的均值
  │    complementary = CompConv(cat([diff, summ]))
  │    → 显式建模"哪些信息只有一个模态拥有"
  │
  ├── 路径3: Balanced（平衡路径）─────────────────────
  │    balanced = BalancedConv((rgb + ir) / 2)
  │    → 稳健的等权融合后备方案
  │
  ├── 三路径质量加权融合 ─────────────────────────────
  │    out = cat([
  │        primary      * (alpha + beta),   ← 主导度
  │        complementary * comp,            ← 互补度
  │        balanced     * (1 - comp),       ← 平衡残差
  │    ])  →  [B, 3C, H, W]
  │    → 1×1 Conv + BN → [B, C, H, W]
  │
  └── 残差连接
       output = ReLU(out + rgb_feat + ir_feat)
       → 保留原始模态信息不丢失
```

#### 3.2.3 三路径的数学关系

设 $P$ 为 Primary 输出，$C$ 为 Complementary 输出，$B$ 为 Balanced 输出，$a = \alpha + \beta = 1$（softmax 约束），$\delta = \text{comp}$：

$$
F_{\text{fused}} = \text{ReLU}\Big(\text{Proj}\big(a \cdot P + \delta \cdot C + (1-\delta) \cdot B\big) + F_{\text{rgb}} + F_{\text{ir}}\Big)
$$

当 $\delta \to 1$（高互补性）：网络主要使用 Primary + Complementary，利用各模态的独特信息
当 $\delta \to 0$（低互补性）：网络退化为 Primary + Balanced，更保守

#### 3.2.4 与 V12 EnhancedModalGate 的对比

| 维度 | V12 EnhancedModalGate | V13 AdaptiveModalFusion |
|------|----------------------|------------------------|
| 融合策略 | 固定学习的 1×1 Conv 门控 | 三路径自适应路由 |
| 输入 | rgb_feat + ir_feat | rgb_feat + ir_feat + alpha + beta + comp |
| 条件性 | 无（对所有样本相同） | 有（根据 MQA 输出动态调整） |
| 互补建模 | 无 | 显式互补路径（差值 + 均值） |
| 残差连接 | 无 | 有（保留原始模态信息） |
| 额外参数 | ~12K (per scale) | ~45K (per scale) |

---

### 3.3 EnhancedModalBranch (EMB) — 增强模态分支

#### 3.3.1 设计动机

V12 的 `LightModalBranch` 仅有 2 层卷积，提取的特征过于浅层，导致：
1. MQA 无法获得足够丰富的特征来准确评估模态质量
2. 单模态特征表达能力不足，限制了后续融合的质量

V13 将分支加深为完整的类 ResNet 结构，并在每个尺度添加 GSE 模块：

#### 3.3.2 架构设计

```
输入: RGB [B, 3, H, W]  或  IR [B, 1, H, W]
  │
  ├── Stem (3层 ConvBNReLU):
  │    3/1 → 32 (stride=2) → 32 → 64
  │    输出: [B, 64, H/2, W/2]
  │
  ├── MaxPool(3, stride=2)
  │    输出: [B, 64, H/4, W/4]
  │
  ├── Layer1: BasicBlock×2 (64→64, stride=1)
  │    → c2: [B, 64, H/4, W/4]
  ├── GSE_V2(64)                              ← 形状感知增强
  │
  ├── Layer2: BasicBlock×3 (64→128, stride=2)
  │    → c3: [B, 128, H/8, W/8]
  ├── GSE_V2(128)                             ← 形状感知增强
  │
  ├── Layer3: BasicBlock×2 (128→256, stride=2)
  │    → c4: [B, 256, H/16, W/16]
  └── GSE_V2(256)                             ← 形状感知增强

输出: c2(64), c3(128), c4(256)
```

#### 3.3.3 与 V12 LightModalBranch 的对比

| 维度 | V12 LightModalBranch | V13 EnhancedModalBranch |
|------|---------------------|------------------------|
| 深度 | 2 层 ConvBNReLU | Stem(3) + Layer1(2) + Layer2(3) + Layer3(2) = 10 层 |
| 形状感知 | 无 | 每个尺度 GSE_V2 |
| 输出尺度 | c2, c3 (2 个) | c2, c3, c4 (3 个) |
| 参数量 (per branch) | ~30K | ~600K |
| 特征质量 | 浅层边缘特征 | 深层语义+形状特征 |
| 为 MQA 提供的判据 | 不够丰富 | 深层统计更具区分性 |

---

### 3.4 QualityAwareAttDecoderBlock (QAD) — 质量感知解码器

#### 3.4.1 设计动机

V12 的 `AttDecoderBlock` 使用通道注意力决定跳跃连接的重要性，但不感知模态质量。V13 在注意力输入中注入 alpha/beta 分数，使解码器知道 "当前 RGB 还是 IR 更有用"，从而动态调节来自不同模态的跳跃连接权重。

#### 3.4.2 架构设计

```
输入: x (decoder feature), skip (skip connection), alpha, beta (可选)
  │
  ├── x_up = interpolate(Conv1x1(x), skip.shape)   → [B, out_ch, H, W]
  ├── skip_w = Conv1x1(skip)                        → [B, out_ch, H, W]
  │
  ├── 条件注意力分支选择 ──────────────────────────────
  │    if alpha, beta 提供:
  │      quality_map = cat([alpha, beta]) → [B, 2, 1, 1]
  │      quality_map.expand(H, W) → [B, 2, H, W]    ← 广播到空间维度
  │      attn_input = cat([x_up, skip_w, quality_map]) → [B, 2*out_ch+2, H, W]
  │      attn = skip_attn_quality(attn_input)         ← 额外 2ch 输入
  │    else:
  │      attn_input = cat([x_up, skip_w]) → [B, 2*out_ch, H, W]
  │      attn = skip_attn_base(attn_input)            ← 标准通道注意力
  │
  ├── skip_w = skip_w * attn    ← 质量感知的跳跃连接权重
  │
  └── output = Refine(cat([x_up, skip_w]))            → [B, out_ch, H, W]
```

#### 3.4.3 注意力机制对比

```
V12 AttDecoderBlock:
  attn_input = cat(x_up, skip_w)          → [B, 2*C, H, W]
  attn = GAP → Conv(C*2 → C/4) → ReLU → Conv(C/4 → C) → Sigmoid
  → 标准 SE-style 通道注意力

V13 QualityAwareAttDecoderBlock:
  attn_input = cat(x_up, skip_w, α, β)   → [B, 2*C+2, H, W]
  attn = GAP → Conv(2*C+2 → C/4) → ReLU → Conv(C/4 → C) → Sigmoid
  → 条件通道注意力（额外感知模态质量）
```

当 alpha 大（RGB 主导）时，来自 RGB 分支的 skip 特征会被更多保留；当 beta 大（IR 主导）时，来自 IR 分支的 skip 特征权重上升。

---

## 四、与 V12 共享模块（不变）

### 4.1 Main4ChBackbone

4 通道（RGB+IR）输入的 ResNet-18 风格主干，输出 c2(64), c3(128), c4(256), c5(512)。

### 4.2 GSE_V2 — 通用形状编码器

- **RHF（Receptive Harmonic Field）**：3 层 depthwise 级联，建模局部谐波响应
- **DASG（Direction-Adaptive Shape Gating）**：4 方向非对称卷积（H/V/D1/D2）+ 通道注意力加权
- **Geometric Mixer**：1×1 融合 RHF 和 DASG 特征，残差 + clamp 输出

### 4.3 ViewAngleEncoder

- **相对位置偏置**：可学习 x/y 方向位置嵌入
- **尺度感知门控**：基于特征统计（均值+极值）的通道缩放
- **方向感知**：4 方向 depthwise 卷积 + Sigmoid 混合

### 4.4 AdaptiveRefinementHead

- **小目标放大**：dual-path 特征检测 + softplus 门控
- **边界感知**：从粗略 logits 检测边界区域，增强边界处特征
- **深度监督**：训练时同时输出主分支和辅助分支 logits

---

## 五、训练策略与损失函数

### 5.1 输出格式

```python
# 训练模式
main_out, aux_out, quality_info = model(fused_input, training=True)
# main_out: [B, 2, H, W]  主分割输出
# aux_out:  [B, 2, H, W]  辅助分割输出（深度监督）
# quality_info: dict       含 alpha, beta, comp（用于日志记录）

# 推理模式
output = model(fused_input, training=False)
# output: [B, 2, H, W]
```

### 5.2 损失函数

沿用 V12 的双损失 + 深度监督：

$$
\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{IoU}}(\hat{y}_{\text{main}}, y) + 0.5 \cdot \mathcal{L}_{\text{Dice}}(\hat{y}_{\text{main}}, y) + 0.4 \cdot \mathcal{L}_{\text{IoU}}(\hat{y}_{\text{aux}}, y)
$$

| 损失 | 作用 |
|------|------|
| IoULoss (主) | 优化前景 IoU，缓解类别不平衡 |
| BinaryDiceLoss (主) | 优化 Dice 系数，增强前景召回率 |
| IoULoss (辅) | 深度监督，帮助中间层学习更好特征 |

### 5.3 Quality Info 记录（非训练参数）

`quality_info` 中的 alpha/beta/comp 已 `.detach()`，不参与梯度回传。它们仅用于：
1. 训练日志记录，观察模型在不同 epoch 的模态质量判断是否合理
2. 可视化分析，了解模型在不同类型样本上的行为

---

## 六、参数量分析

### 6.1 总参数

| 项目 | 数值 |
|------|------|
| 总参数量 | **25.68M** |
| 可训练参数量 | **25.68M** |

### 6.2 各模块参数分布

| 模块 | 参数量 (估) | 占比 | 说明 |
|------|------------|------|------|
| Main4ChBackbone | ~4.6M | 18% | ResNet-18 风格主干 |
| EnhancedModalBranch ×2 | ~12.0M | 47% | 两个深度分支 + GSE |
| ModalityQualityAssessor | ~0.1M | <1% | 轻量质量评估 |
| AdaptiveModalFusion ×2 | ~0.3M | 1% | 三路径融合（×2尺度） |
| GSE_V2 ×4 | ~1.2M | 5% | 主干各尺度形状编码 |
| ViewAngleEncoder ×2 | ~0.4M | 2% | 视角编码 |
| QualityAwareDecoder ×3 | ~1.5M | 6% | 质量感知解码器 |
| AdaptiveRefinementHead | ~0.6M | 2% | 精炼头 |
| 其他（BN/Conv等） | ~5.0M | 19% | 各处1×1投影和归一化 |

### 6.3 相比 V12 的增量

| 项目 | V12 | V13 | 增量 | 原因 |
|------|-----|-----|------|------|
| 总参数 | ~22M | 25.68M | +3.68M (+17%) | EMB 替代轻量分支 |
| 模态分支 | ~0.06M | ~12.0M | +11.94M | 深度 + GSE |
| 融合模块 | ~0.02M | ~0.3M | +0.28M | 三路径替代门控 |
| 质量评估 | 0 | ~0.1M | +0.1M | 新增 MQA |
| 解码器 | ~1.0M | ~1.5M | +0.5M | 双分支注意力 |

> **注意**：EMB 是参数增量的主要来源。如需控制参数量，可将 `branches_depth` 参数从默认 2 减为 1，参数量降至约 ~18M。

---

## 七、推理特性

### 7.1 输入输出

```python
# 输入: [B, 4, H, W] — RGB(3ch) + IR(1ch) 在 channel 维度拼接
# 输出: [B, 2, H, W] — 二分类 logits (背景=0, 前景=1)
```

### 7.2 推理模式与训练模式的区别

| 特性 | training=True | training=False |
|------|--------------|----------------|
| 主输出 | main_out [B, 2, H, W] | output [B, 2, H, W] |
| 辅助输出 | aux_out [B, 2, H, W] | 无 |
| 质量信息 | quality_info dict | 无 |
| Dropout/BN | 训练模式 | eval 模式 |

### 7.3 可关闭的模块

所有主要模块均可通过 `__init__` 参数关闭，便于消融实验：

```python
# 完整 V13
model = RONet_V13(num_classes=2)

# 关闭质量评估和自适应融合（退化为 V12 变体）
model = RONet_V13(
    num_classes=2,
    use_quality_assessor=False,
    use_adaptive_fusion=False,
    use_quality_decoder=False,
)

# 仅关闭增强分支（使用 V12 风格轻量分支）
model = RONet_V13(
    num_classes=2,
    use_enhanced_branches=False,
    use_quality_assessor=False,
    use_adaptive_fusion=False,
)
```

---

## 八、消融实验设计

### 8.1 建议的消融实验

| 实验编号 | 配置 | 验证目标 |
|---------|------|---------|
| A0 | V13 完整版 | 完整性能基线 |
| A1 | V13 (no quality assessor) | MQA 的贡献 |
| A2 | V13 (no adaptive fusion, 用简单 concat+conv) | 三路径融合 vs 简单融合 |
| A3 | V13 (no enhanced branches, 用 V12 LightModalBranch) | 深度分支的价值 |
| A4 | V13 (no quality decoder, 用 V12 AttDecoder) | 质量感知解码器的贡献 |
| A5 | V12 (V12 完整版) | V12 基线对比 |

### 8.2 Quality Info 分析

训练过程中记录 alpha/beta/comp 的分布变化：
- alpha 分布是否随 epoch 收敛到合理范围
- 不同 batch 中 alpha 的方差是否反映了场景多样性
- comp 分数是否在训练后期趋于稳定

---

## 九、从 V12 到 V13 的设计演变总结

```
V12 核心思路: "双模态融合 + 形状编码 + 视角感知 + 精炼头"
  ↓ 增强分支深度，为质量评估提供更丰富的特征
  ↓ 新增模态质量评估，让网络"知道"哪个模态更有用
  ↓ 用质量分数驱动融合路由和解码器注意力
V13 核心思路: "自适应模态感知 + 质量驱动路由 + 三路径融合"
```

### 关键设计原则

1. **质量评估先于融合**：先判断，再路由。不是先融合再调整，而是先评估模态质量再决定如何融合。

2. **三路径互补**：主导路径（利用强模态）、互补路径（提取独特信息）、平衡路径（稳健后备），三者通过质量分数自适应组合。

3. **信息流自顶向下传递**：质量评估结果不仅影响融合层，还传递到解码器的每一层 skip-attention，实现全局质量感知。

4. **残差保持**：所有新增模块都使用残差连接，确保即使质量评估不准确，也不会丢失原始特征信息。

5. **可关闭设计**：所有模块都可通过开关参数控制，便于验证每个组件的独立贡献。
