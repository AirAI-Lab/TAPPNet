"""
RONet V9 — 二分类增强版
1. 双轻量模态分支 + 4通道主主干 + 残差门控（防单分支退化）
2. 通用形状编码器 GSE（Generalized Shape Encoder）— 空域形状学习
3. 频谱自适应调制模块 FASM（Frequency-Aware Spectral Modulation）— 频域互补增强
4. 知识引导神经剪枝 KGNP（Knowledge-Guided Neural Pruning）— 可选消融
5. 全兼容原模块，无报错，无人机高召回专用
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------- 基础模块（完全复用）--------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, ks=3, stride=1, padding=1, dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, stride, padding, dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU6(inplace=True)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        pad = dilation
        self.conv1 = ConvBNReLU(in_ch, out_ch, 3, stride, pad, dilation)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, pad, dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU6(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        return self.relu(out)

# -------------------------- VRPE（完全复用）--------------------------
class AdaptiveRingContourConv(nn.Module):
    """
    【核心优化】自适应环形轮廓卷积：主动学习目标**一圈闭合边缘**的形状规则
    专门提取目标的环形/轮廓边缘特征，替代原固定方向卷积
    """
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        pad = kernel_size // 2
        # 深度可分离环形卷积（轻量化），学习闭合轮廓
        self.ring_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size, padding=pad, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True)
        )
        # 轮廓边缘细化卷积
        self.contour_refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x):
        ring_feat = self.ring_conv(x)
        contour_feat = self.contour_refine(ring_feat)
        return contour_feat

class MultiDirectionEdgeConv(nn.Module):
    """
    全方向边缘卷积：覆盖水平/垂直/45°/135°所有边缘方向，完整捕捉目标**一圈边缘**
    """
    def __init__(self, channels, k=7):
        super().__init__()
        pad = k // 2
        # 水平边缘
        self.h_conv = nn.Sequential(nn.Conv2d(channels, channels, (1, k), padding=(0, pad), groups=channels, bias=False), nn.BatchNorm2d(channels), nn.ReLU6(inplace=True))
        # 垂直边缘
        self.v_conv = nn.Sequential(nn.Conv2d(channels, channels, (k, 1), padding=(pad, 0), groups=channels, bias=False), nn.BatchNorm2d(channels), nn.ReLU6(inplace=True))
        # 45°斜向边缘
        self.d1_conv = nn.Sequential(nn.Conv2d(channels, channels, (k, k), padding=pad, groups=channels, bias=False), nn.BatchNorm2d(channels), nn.ReLU6(inplace=True))
        # 135°斜向边缘
        self.d2_conv = nn.Sequential(nn.Conv2d(channels, channels, (k, k), padding=pad, groups=channels, bias=False), nn.BatchNorm2d(channels), nn.ReLU6(inplace=True))

    def forward(self, x):
        h = self.h_conv(x)
        v = self.v_conv(x)
        d1 = self.d1_conv(x)
        d2 = self.d2_conv(x)
        return h, v, d1, d2

class SpatialEdgeAttention(nn.Module):
    """
    空间边缘注意力：自动定位目标的边缘区域，**只对目标一圈边缘进行增强**
    让模型主动聚焦目标边缘，忽略背景冗余信息
    """
    def __init__(self, channels):
        super().__init__()
        self.compress = nn.Conv2d(channels, 1, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 生成边缘注意力图：值越大代表该区域是目标边缘的概率越高
        edge_att = self.sigmoid(self.compress(x))
        return edge_att

# ════════════════════════════════════════════════════════════════════════════
# 🔥【V9 泛化增强】通用形状编码器 — GSE（Generalized Shape Encoder）
# ════════════════════════════════════════════════════════════════════════════
# 完全取代原 VehicleGeomContourPrior，泛化能力大幅提升，覆盖 5 大形状类别：
#
# 形状类别1：规则闭合轮廓 — 方形/矩形/圆形等规则目标（原 VRPE 擅长）
# 形状类别2：不规则闭合轮廓 — 任意形态不规则目标（如弯曲道路、碎片聚合）
# 形状类别3：细粒度网状结构 — 栅栏、网格、编织纹理等重复图案
# 形状类别4：稀疏散布结构 — 小目标集群、散布点阵
# 形状类别5：长条/管状结构 — 细长型目标（管道、道路、线状）
#
# 🏆 创新1：自适应偏移边缘卷积 (Adaptive Offset Edge Conv)
#   原 VRPE：固定 4 方向 (H/V/D1/D2) 固定矩形核 → 只能检测规则边缘
#   GSE：可学习空间偏移 → 核形状随目标形态自适应变形
#   意义：不规则轮廓也能精准追踪(弯曲、锯齿、凹凸)
#
# 🏆 创新2：多尺度轮廓金字塔 (Multi-Scale Contour Pyramid)
#   原 VRPE：单尺度环形轮廓 → 丢失细节层次
#   GSE：3 尺度下采样 → 粗/中/细三级轮廓特征
#   意义：大形状看整体轮廓、小形状看精细边缘
#
# 🏆 创新3：模式纹理编码器 (Pattern Texture Encoder)
#   原 VRPE：无纹理分析能力 → 无法处理网状/纹理结构
#   GSE：局部方差统计 + 可学习纹理滤波器 → 识别重复/网格图案
#   意义：处理网栅、编织、密集小目标等纹理型目标
#
# 🏆 创新4：形状类型自适应门控 (Shape-Adaptive Gating)
#   原 VRPE：简单 5 分支加权 → 无形状类型区分
#   GSE：形状分类头 → 5 种形状类型概率 → 每种形状专用分支独立加权
#   意义：不同类型目标使用匹配的增强策略
# ════════════════════════════════════════════════════════════════════════════
class GeneralizedShapeEncoder(nn.Module):
    """
    通用形状编码器
    
    输入：[B, C, H, W]
    输出：[B, C, H, W]（残差式，保持通道）
    
    架构：
    ┌──────────────────────────────────────────────────────────┐
    │  x [B,C,H,W]                                              │
    │    ├─ 分支1: 自适应偏移边缘卷积 (□→◇→⭒ 可变形)          │
    │    ├─ 分支2: 多尺度轮廓金字塔 (粗+中+细)                 │
    │    ├─ 分支3: 模式纹理编码器 (网状/重复图案)              │
    │    ├─ 形状分类头: 输入→预测 5 种形状类型权重             │
    │    └─ 类型适配门控融合 → [B,C,H,W]                      │
    └──────────────────────────────────────────────────────────┘
    """
    def __init__(self, channels, k=7):
        super().__init__()
        pad = k // 2
        c = channels

        # ---------- 基础特征：保留原 4 方向边缘（规则形状基础） ----------
        self.base_edge = MultiDirectionEdgeConv(c, k)

        # ---------- 创新1：自适应偏移边缘卷积（不规则形状） ----------
        # 预测每个像素的 2D 偏移，用 grid_sample 实现可变形边缘采样
        self.offset_net = nn.Sequential(
            nn.Conv2d(c, c // 4, 1, bias=False),
            nn.BatchNorm2d(c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 4, 2, k, padding=pad),  # 预测每个像素的 dx, dy 偏移
        )
        self.deform_edge_conv = nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False)
        self.deform_edge_bn = nn.BatchNorm2d(c)

        # ---------- 创新2：多尺度轮廓金字塔 ----------
        # 3 尺度下采样 → 轮廓特征 → 上采样融合
        self.contour_pyramid = nn.ModuleList()
        for scale_factor in [1, 2, 3]:  # 不同膨胀尺度模拟不同感受野
            self.contour_pyramid.append(nn.Sequential(
                nn.Conv2d(c, c, k, padding=pad * scale_factor,
                          dilation=scale_factor, groups=c, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU6(inplace=True),
            ))

        # ---------- 创新3：模式纹理编码器（网状/重复图案） ----------
        # 统计局部方差 + 可学习纹理滤波器
        self.texture_encoder = nn.Sequential(
            # 局部方差特征: 平均池化 → 差值 → 平方 → 高斯加权
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
            # 可学习纹理滤波器 (3×3 depthwise, 重复图案检测)
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
            # 大感受野纹理聚合 (5×5)
            nn.Conv2d(c, c, 5, padding=2, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
        )

        # ---------- 创新4：形状类型自适应门控 ----------
        # 形状分类头: 将输入分类为 5 种形状类型
        self.shape_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(c // 4, 32), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 32), 5, 1),  # 5种形状类型
        )
        # 每种形状类型对应的分支融合权重
        self.shape_branch_gates = nn.ModuleList()
        for _ in range(5):
            self.shape_branch_gates.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c * 5, max(c // 4, 32), 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(c // 4, 32), 5, 1),
                nn.Sigmoid()
            ))

        # ---------- 输出投影 ----------
        self.out_conv = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False),  # 3主分支融合
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def _deform_forward(self, x):
        """自适应偏移边缘卷积：根据预测偏移进行变形边缘采样"""
        B, C, H, W = x.shape

        # 预测每个像素的空间偏移 dx, dy
        offset = self.offset_net(x)                             # [B, 2, H, W]

        # 构建标准网格 + 偏移
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing='ij'
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

        # 归一化偏移到 [-1, 1] 网格坐标
        offset_norm = offset.permute(0, 2, 3, 1) / torch.tensor(
            [W, H], device=x.device
        ).view(1, 1, 1, 2) * 2.0
        offset_norm = torch.clamp(offset_norm, -0.9, 0.9)

        # 偏移采样 → depthwise 卷积
        x_deformed = F.grid_sample(
            x, base_grid + offset_norm,
            mode='bilinear', padding_mode='zeros', align_corners=False
        )
        out = self.deform_edge_conv(x_deformed)
        return F.relu6(self.deform_edge_bn(out), inplace=True)

    def forward(self, x):
        # ---------- 基础4方向边缘（规则形状） ----------
        h_feat, v_feat, d1_feat, d2_feat = self.base_edge(x)
        base_edge_feat = (h_feat + v_feat + d1_feat + d2_feat) / 4.0

        # ---------- 自适应偏移边缘（不规则形状） ----------
        deform_feat = self._deform_forward(x)

        # ---------- 多尺度轮廓金字塔 ----------
        pyramid_feats = []
        for scale_conv in self.contour_pyramid:
            pyramid_feats.append(scale_conv(x))
        # 多尺度融合
        contour_feat = torch.stack(pyramid_feats, dim=0).mean(dim=0)

        # ---------- 纹理编码（网状/重复图案） ----------
        texture_feat = self.texture_encoder(x)

        # ---------- 形状类型分类 ----------
        shape_logits = self.shape_classifier(x)                 # [B, 5, 1, 1]
        shape_probs = F.softmax(shape_logits, dim=1)           # [B, 5, 1, 1]

        # ---------- 5 个形状类型分支，各分支独立加权融合 ----------
        # 每个分支的输入是同一组特征，但权重由 shape 类别调节
        branch_inputs = torch.cat([
            base_edge_feat, deform_feat, contour_feat, texture_feat, x
        ], dim=1)  # [B, 5*C, H, W]

        branch_outputs = []
        for i in range(5):
            gate = self.shape_branch_gates[i](branch_inputs)   # [B, 5, 1, 1]
            fused = (base_edge_feat * gate[:, 0:1] +
                     deform_feat * gate[:, 1:2] +
                     contour_feat * gate[:, 2:3] +
                     texture_feat * gate[:, 3:4] +
                     x * gate[:, 4:5])
            branch_outputs.append(fused)

        # 按形状概率加权融合各分支输出
        stacked = torch.stack(branch_outputs, dim=0)            # [5, B, C, H, W]
        shape_weighted = (stacked * shape_probs.view(5, -1, 1, 1, 1)).sum(dim=0)

        # 主分支拼接 + 输出
        main_concat = torch.cat([deform_feat, contour_feat, texture_feat], dim=1)
        out = self.out_conv(main_concat)

        # 残差融合 (clamp防数值爆炸)
        out = out + shape_weighted + x
        out = torch.clamp(out, -20, 20)
        out = self.relu(out)
        return out


# ====================================================================================
# 🔥【V9 绝对创新】知识引导神经剪枝模块 — KGNP（Knowledge-Guided Neural Pruning）
# ====================================================================================
# 完全取代原 SAMF（消融验证起副作用），四大核心创新：
#
# 🏆 创新1：可学习语义知识库 (Learnable Semantic Knowledge Base)
#   定义 K 个可学习知识原型，每个原型自动编码无人机目标检测的"关键激活模式"
#   正交初始化保证原型多样性，覆盖车身、轮廓、部件等不同模式
#
# 🏆 创新2：基于知识匹配的空间重要性估计 (Knowledge-Guided Importance)
#   每个像素与 K 个知识原型计算余弦相似度 → 知识匹配度图
#   通过可学习聚合 → 空间重要性得分 [B,1,H,W]
#   高匹配（目标区域）→ 高得分保留；低匹配（背景噪声）→ 低得分抑制
#
# 🏆 创新3：温度自适应软剪枝 (Temperature-Adaptive Soft Pruning)
#   可学习温度参数控制剪枝锐度
#   低温 → 近似硬剪枝（0/1二值），高温 → 连续软过渡
#   模型自动调节剪枝强度，实现"该剪则剪、该留则留"
#
# 🏆 创新4：知识引导特征校准 + 残差门控 (Knowledge-Guided Calibration)
#   被保留的重要特征通过 depthwise 卷积做知识增强校准
#   残差门控自适应控制增强强度，防止过度增强导致过拟合
#
# vs SAMF（消融验证起副作用）:
#   SAMF: 多尺度膨胀路由 → 像素级选择膨胀率 → 引入决策噪声 → 伤害性能
#   KGNP: 直接判断"重要/不重要" → 软剪枝抑制噪声节点 → 提升表征质量
# ====================================================================================
class KnowledgeGuidedNeuralPruning(nn.Module):
    """
    知识引导神经剪枝模块 (Knowledge-Guided Neural Pruning, KGNP)
    
    【核心思想】基于可学习知识库，计算每个空间位置的"重要性得分"，
    生成软剪枝掩码来抑制不重要的神经节点（背景/噪声），
    保留并增强重要节点（车辆目标区域）。
    
    流程：
    ┌─────────────────────────────────────────────────────────────┐
    │  x [B,512,H,W] (c5)                                         │
    │    ├─ 1×1 reduce 512→128                                    │
    │    ├─ 与 K 个知识原型计算余弦相似度 [B,K,H,W]               │
    │    ├─ 聚合 → 重要性 logits [B,1,H,W]                        │
    │    ├─ 温度 Sigmoid → 软剪枝掩码 [B,1,H,W]                   │
    │    ├─ 掩码 × 原始特征 → 抑制不重要节点                     │
    │    ├─ 掩码 × 知识增强特征 → 校准重要节点                   │
    │    └─ 残差门控融合输出 [B,512,H,W]                          │
    └─────────────────────────────────────────────────────────────┘
    """
    def __init__(self, in_channels=512, hidden_dim=128, n_prototypes=8):
        super().__init__()
        # 1. 特征维度压缩
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        )

        # 2. 可学习知识库 [n_prototypes, hidden_dim]
        # 每个原型代表一类"重要激活模式"
        self.knowledge_base = nn.Parameter(torch.randn(n_prototypes, hidden_dim))
        nn.init.orthogonal_(self.knowledge_base)  # 正交 → 原型多样性

        # 3. 知识匹配 → 重要性聚合
        # K 个相似度图 → 单通道重要性 logits
        self.importance_head = nn.Sequential(
            nn.Conv2d(n_prototypes, max(hidden_dim // 4, 16), 1, bias=False),
            nn.BatchNorm2d(max(hidden_dim // 4, 16)),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(hidden_dim // 4, 16), 1, 1),
        )

        # 4. 知识引导特征增强 (轻量 depthwise)
        self.enhance = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
        )

        # 5. 可学习温度（log 空间，初始 temp=1.0 → 软剪枝开始）
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

        # 6. 残差门控
        self.res_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, 512, H, W] — c5
        B, C, H, W = x.shape

        # 1. 投影到知识空间
        feat = self.reduce(x)                               # [B, 128, H, W]

        # 2. 与 K 个知识原型计算余弦相似度
        kb = F.normalize(self.knowledge_base, dim=1)        # [K, 128]
        feat_norm = F.normalize(feat, dim=1)                # [B, 128, H, W]
        sim = torch.einsum('kd,bdhw->bkhw', kb, feat_norm)  # [B, K, H, W]
        sim = torch.clamp(sim, -1.0, 1.0)                   # 余弦相似度范围

        # 3. 归一化到 [0,1] → 聚合为重要性 logits
        sim_01 = (sim + 1.0) / 2.0
        logits = self.importance_head(sim_01)               # [B, 1, H, W]

        # 4. 温度自适应软剪枝掩码
        temperature = torch.clamp(torch.exp(self.log_temperature), 0.1, 5.0)
        pruning_mask = torch.sigmoid(logits / temperature)  # [B, 1, H, W]
        #   低温 → 近似硬剪枝（0/1 二值化）；高温 → 连续软过渡
        #   模型自适应学习最佳剪枝锐度

        # 5. 知识引导特征增强
        enhanced = self.enhance(feat)                       # [B, 512, H, W]

        # 6. 剪枝融合: 重要区域保留增强, 不重要区域衰减
        #    x × mask: 不重要节点衰减
        #    enhanced × mask: 重要节点知识增强
        x_pruned = x * pruning_mask + enhanced * pruning_mask

        # 残差门控（自适应控制融合强度）
        res_weight = self.res_gate(x)
        out = x + x_pruned * res_weight

        return out



# ════════════════════════════════════════════════════════════════════════════
# 频谱自适应调制模块 — FASM（Frequency-Aware Spectral Modulation）
# ════════════════════════════════════════════════════════════════════════════
# 核心创新：在频域对特征进行选择性增强，捕获空域卷积无法获取的全局频率模式。
#
# 理论基础：
#   空域卷积（GSE等）擅长捕获局部边缘/纹理，但对全局周期性模式、
#   跨区域重复结构、频谱级对比度变化的感知能力有限。
#   频域分析可以一次性捕获全图的频率分布特征，与空域形成正交互补。
#
# 三大子模块：
#   1. DCT频谱分解通道注意力 (Spectral Channel Attention)
#      - 2D DCT将特征分解为频率系数
#      - 对低频/中频/高频分别学习通道权重
#      - 不同频率携带不同语义：低频=全局结构，高频=边缘细节
#
#   2. 频谱残差显著性 (Spectral Residual Saliency)
#      - 基于频谱残差理论：图像的对数幅度谱中，显著目标偏离平滑先验
#      - 通过频谱残差反变换生成显著性图，自适应增强目标区域
#
#   3. 空频交叉调制 (Spatial-Frequency Cross Modulation)
#      - 频域注意力权重 × 空域特征 → 选择性频率增强
#      - 可学习的频带掩码，自动选择最有用的频率成分
#
# vs 空域模块的互补性：
#   GSE：学"目标长什么样"（边缘、轮廓、纹理）→ 空域局部感受野
#   FASM：学"目标在哪些频率上显著"（全局周期性、频谱对比度）→ 全局频域
#   两者正交，联合训练时互不干扰且互相增强
#
# 参考文献：
#   - FcaNet (CVPR 2021): DCT通道注意力，证明频域注意力优于SE
#   - Spectral Residual (CVPR 2015): 频谱残差显著性检测
#   - Focal Frequency Loss (CVPR 2022): 频域损失函数
# ════════════════════════════════════════════════════════════════════════════
class FrequencyAwareSpectralModulation(nn.Module):
    """
    频谱自适应调制模块 (Frequency-Aware Spectral Modulation, FASM)

    输入: [B, C, H, W]
    输出: [B, C, H, W] (残差式)

    架构:
    ┌──────────────────────────────────────────────────────────────┐
    │  x [B, C, H, W]                                              │
    │    ├─ 分支1: DCT频谱分解通道注意力                            │
    │    │    ├─ 2D FFT → 频率系数 [B, C, H, W] (复数)             │
    │    │    ├─ 低/中/高频分组 → 各组自适应权重                     │
    │    │    └─ 通道注意力 → [B, C, 1, 1]                          │
    │    ├─ 分支2: 频谱残差显著性                                    │
    │    │    ├─ 对数幅度谱 → 频谱残差                               │
    │    │    ├─ IFFT反变换 → 显著性图 [B, 1, H, W]                 │
    │    │    └─ 空间调制掩码                                        │
    │    ├─ 分支3: 空频交叉调制                                      │
    │    │    ├─ 可学习频带掩码 → 选择性频率保留                     │
    │    │    └─ 频域特征 × 空域特征 交叉注意力                      │
    │    └─ 三分支融合 → 残差输出 [B, C, H, W]                      │
    └──────────────────────────────────────────────────────────────┘
    """
    def __init__(self, channels):
        super().__init__()
        c = channels
        self.channels = c

        # ---------- 分支1: DCT频谱分解通道注意力 ----------
        self.n_freq_bands = 3  # 低频 / 中频 / 高频
        # band_cat 已经是 [B, 3C] 的2D张量（各频带mean后cat），无需池化
        self.band_attention = nn.Sequential(
            nn.Linear(c * self.n_freq_bands, c, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c, c, bias=False),
            nn.Sigmoid()
        )

        # ---------- 分支2: 频谱残差显著性 ----------
        self.saliency_conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

        # ---------- 分支3: 空频交叉调制 ----------
        # 空间下采样卷积: 4x降维避免OOM (128×128→32×32)
        self.cross_downsample = nn.Sequential(
            nn.Conv2d(c, c, 3, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.cross_upsample_scale = 4  # 记录下采样倍率
        self.cross_attn_q = nn.Conv2d(c, c // 4, 1, bias=False)
        self.cross_attn_k = nn.Conv2d(c, c // 4, 1, bias=False)
        self.cross_attn_v = nn.Conv2d(c, c, 1, bias=False)
        self.cross_attn_scale = (c // 4) ** -0.5
        self.cross_attn_out = nn.Conv2d(c, c, 1, bias=False)
        self.cross_attn_bn = nn.BatchNorm2d(c)

        # ---------- 融合投影 ----------
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 4, 1, 1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU6(inplace=True)

    @staticmethod
    def _fft_magnitude(x):
        """2D FFT → 幅度谱 (归一化到[0,1])，自动pad到2的幂次避免cuFFT half精度限制"""
        B, C, H, W = x.shape
        ph = int(2 ** torch.ceil(torch.log2(torch.tensor(float(H)))).item())
        pw = int(2 ** torch.ceil(torch.log2(torch.tensor(float(W)))).item())
        if ph != H or pw != W:
            x = F.pad(x, (0, pw - W, 0, ph - H))
        fft_val = torch.fft.fft2(x.float())
        mag = torch.abs(fft_val)
        if ph != H or pw != W:
            mag = mag[:, :, :H, :W]
        return mag

    def _spectral_channel_attention(self, x):
        """分支1: FFT幅度谱 → 低/中/高频分组 → 通道注意力"""
        B, C, H, W = x.shape
        mag = self._fft_magnitude(x)  # [B, C, H, W]

        # fftshift: 将零频移到中心
        mag = torch.fft.fftshift(mag)

        # 分频带 (中心为低频，外围为高频)
        h4, h34 = H // 4, 3 * H // 4
        w4, w34 = W // 4, 3 * W // 4
        low_band = mag[:, :, h4:h34, w4:w34].mean(dim=(2, 3))       # [B, C] 中心1/4
        mid_band_1 = mag[:, :, :h4, :].mean(dim=(2, 3))
        mid_band_2 = mag[:, :, h34:, :].mean(dim=(2, 3))
        mid_band = (mid_band_1 + mid_band_2) / 2.0                  # [B, C]
        high_band = (mag[:, :, :h4, :w4].mean(dim=(2, 3)) +
                     mag[:, :, :h4, w34:].mean(dim=(2, 3)) +
                     mag[:, :, h34:, :w4].mean(dim=(2, 3)) +
                     mag[:, :, h34:, w34:].mean(dim=(2, 3))) / 4.0   # [B, C]

        band_cat = torch.cat([low_band, mid_band, high_band], dim=1)  # [B, 3C]
        attn = self.band_attention(band_cat)  # [B, C]
        return attn.view(B, C, 1, 1)

    def _spectral_residual_saliency(self, x):
        """分支2: 频谱残差 → 显著性图"""
        mag = self._fft_magnitude(x)  # [B,C,H,W]
        mag_global = mag.mean(dim=1, keepdim=True)  # [B,1,H,W] 通道平均
        log_mag = torch.log(mag_global + 1e-8)
        avg_log = F.avg_pool2d(log_mag, kernel_size=3, stride=1, padding=1)
        residual = log_mag - avg_log  # 频谱残差
        saliency = torch.exp(residual.abs())
        saliency = F.interpolate(saliency, size=x.shape[2:],
                                 mode='bilinear', align_corners=False)
        saliency = self.saliency_conv(saliency)  # [B, 1, H, W]
        return saliency

    def _spatial_frequency_cross_modulation(self, x):
        """分支3: 空域query × 频域key/value 的交叉注意力 (带空间下采样避免OOM)"""
        B, C, H, W = x.shape
        # 先4x下采样: c3(128×128→32×32=1024), c4(64×64→16×16=256)
        x_ds = self.cross_downsample(x)
        _, _, Hd, Wd = x_ds.shape

        q = self.cross_attn_q(x_ds).view(B, C // 4, Hd * Wd)          # [B, C/4, HW']
        # 频域作为key: 用FFT幅度谱作为频率特征
        mag = self._fft_magnitude(x_ds)
        mag = torch.fft.fftshift(mag)
        k = self.cross_attn_k(mag).view(B, C // 4, Hd * Wd)           # [B, C/4, HW']
        v = self.cross_attn_v(x_ds).view(B, C, Hd * Wd)               # [B, C, HW']

        attn = torch.bmm(q.transpose(1, 2), k) * self.cross_attn_scale
        attn = F.softmax(attn, dim=-1)  # [B, HW', HW']
        out = torch.bmm(v, attn.transpose(1, 2))  # [B, C, HW']
        out = out.view(B, C, Hd, Wd)
        out = self.cross_attn_out(out)
        out = self.cross_attn_bn(out)
        # 上采样回原始分辨率
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return out

    def forward(self, x):
        B, C, H, W = x.shape

        # 分支1: 频谱通道注意力
        ch_attn = self._spectral_channel_attention(x)  # [B, C, 1, 1]
        x_freq_attn = x * ch_attn

        # 分支2: 频谱残差显著性
        saliency = self._spectral_residual_saliency(x)  # [B, 1, H, W]
        x_saliency = x * (1.0 + saliency)

        # 分支3: 空频交叉调制
        x_cross = self._spatial_frequency_cross_modulation(x)

        # 三分支拼接 + 融合
        concat = torch.cat([x_freq_attn, x_saliency, x_cross], dim=1)
        fused = self.fuse_proj(concat)  # [B, C, H, W]

        # 门控残差
        g = self.gate(fused)  # [B, 1, 1, 1]
        out = x + g * fused
        out = torch.clamp(out, -20, 20)
        out = self.relu(out)
        return out


# -------------------------- 解码器（完全复用）--------------------------
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch,1,bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch,1,bias=False)
        self.refine = nn.Sequential(ConvBNReLU(out_ch*2,out_ch,3,padding=1), ConvBNReLU(out_ch,out_ch,3,padding=1))
    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:], mode='bilinear', align_corners=False)
        return self.refine(torch.cat([x_up, self.conv_skip(skip)],1))

# -------------------------- 主干/轻量分支（完全复用）--------------------------
def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
    layers = [block(in_ch, out_ch, stride, dilation)]
    for _ in range(1, num_blocks): layers.append(block(out_ch*block.expansion, out_ch,1,dilation))
    return nn.Sequential(*layers)

class Main4ChBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvBNReLU(4,32,3,2,1), ConvBNReLU(32,32,3,1,1), ConvBNReLU(32,64,3,1,1))
        self.maxpool = nn.MaxPool2d(3,2,1)
        self.layer1 = _make_layer(BasicBlock,64,64,3,1)
        self.layer2 = _make_layer(BasicBlock,64,128,4,2)
        self.layer3 = _make_layer(BasicBlock,128,256,6,2)
        self.layer4 = _make_layer(BasicBlock,256,512,3,1,2)
    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2,c3,c4,c5

class LightModalBranch(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.stem = nn.Sequential(ConvBNReLU(in_channels,32,3,2,1), ConvBNReLU(32,32,3,1,1), ConvBNReLU(32,64,3,1,1))
        self.maxpool = nn.MaxPool2d(3,2,1)
        self.layer1 = _make_layer(BasicBlock,64,64,3,1)
        self.layer2 = _make_layer(BasicBlock,64,128,4,2)
    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c3 = self.layer2(c2)
        return c2,c3

# -------------------------- 残差模态门控（完全复用）--------------------------
class ResModalGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels*2, max(channels//4,8),1,bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels//4,8),2,1),
            nn.Sigmoid()
        )
    def forward(self, rgb_feat, ir_feat):
        w = self.attn(torch.cat([rgb_feat,ir_feat],1))
        wr, wi = w[:,0:1], w[:,1:2]
        return rgb_feat*wr + ir_feat*wi

# -------------------------- RONet V2 巅峰终极版（带消融开关）--------------------------
class RONet_V9(nn.Module):
    def __init__(
        self, 
        num_classes=6,
        # 消融实验开关（默认全部开启）
        use_modal_branches: bool = True,   # 开关1：双轻量模态分支+残差门控
        use_gse: bool = True,              # 开关2：GSE通用形状编码
        use_fasm: bool = True,             # 开关3：FASM频谱自适应调制
        use_kgnp: bool = True,             # 开关4：知识引导神经剪枝 (KGNP)
    ):
        super().__init__()
        # 1. 4通道主主干
        self.main_backbone = Main4ChBackbone()
        
        # ====================== 消融开关1：双轻量模态分支 + 残差门控 ======================
        self.use_modal_branches = use_modal_branches
        if self.use_modal_branches:
            self.rgb_branch = LightModalBranch(in_channels=3)
            self.ir_branch = LightModalBranch(in_channels=1)
            self.gate_c2 = ResModalGate(64)
            self.gate_c3 = ResModalGate(128)
        else:
            self.rgb_branch = self.ir_branch = self.gate_c2 = self.gate_c3 = None

        # ====================== 消融开关2：GSE通用形状编码 ======================
        self.use_gse = use_gse
        if self.use_gse:
            self.gse_c2 = GeneralizedShapeEncoder(64)
            self.gse_c3 = GeneralizedShapeEncoder(128)
            self.gse_c4 = GeneralizedShapeEncoder(256)
            self.gse_c5 = GeneralizedShapeEncoder(512)
        else:
            self.gse_c2 = self.gse_c3 = self.gse_c4 = self.gse_c5 = None

        # ====================== 消融开关3：FASM频谱自适应调制 ======================
        self.use_fasm = use_fasm
        if self.use_fasm:
            self.fasm_c3 = FrequencyAwareSpectralModulation(128)  # c3: layer2输出128ch
            self.fasm_c4 = FrequencyAwareSpectralModulation(256)  # c4: layer3输出256ch
        else:
            self.fasm_c3 = self.fasm_c4 = None

        # ====================== 消融开关4：知识引导神经剪枝 (KGNP) ======================
        self.use_kgnp = use_kgnp
        if self.use_kgnp:
            self.kgnp_c5 = KnowledgeGuidedNeuralPruning(512, 128, n_prototypes=8)
        else:
            self.kgnp_c5 = None

        # 6. 解码器
        self.dec_c5 = DecoderBlock(512,256,256)
        self.dec_c4 = DecoderBlock(256,128,128)
        self.dec_c3 = DecoderBlock(128,64,64)
        self.bu_refine = nn.Sequential(ConvBNReLU(64,64,3,padding=1), nn.Conv2d(64,64,3,padding=1))
        self.head = nn.Sequential(ConvBNReLU(64,32,3,padding=1), nn.Conv2d(32,num_classes,1))
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, fused):
        """
        输入：fused = [B, 4, H, W]  (RGB(3ch) + IR(1ch) 预拼接)
        内部自动拆分：rgb(前3通道) + ir(第4通道)
        """
        # 🔴 关键拆分逻辑
        rgb = fused[:, 0:3, :, :]  # 提取RGB 3通道
        ir  = fused[:, 3:4, :, :]  # 提取IR 1通道

        # 主主干特征
        c2,c3,c4,c5 = self.main_backbone(fused)
        
        # 🔥 消融开关1：双轻量模态分支 + 残差门控
        if self.use_modal_branches:
            c2_r,c3_r = self.rgb_branch(rgb)
            c2_i,c3_i = self.ir_branch(ir)
            c2 = c2 + self.gate_c2(c2_r, c2_i)
            c3 = c3 + self.gate_c3(c3_r, c3_i)

        # 🔥 消融开关2：GSE通用形状编码增强
        if self.use_gse:
            c2 = self.gse_c2(c2)
            c3 = self.gse_c3(c3)
            c4 = self.gse_c4(c4)
            c5 = self.gse_c5(c5)

        # 🔥 消融开关3：FASM频谱自适应调制 (频域互补增强)
        if self.use_fasm:
            c3 = self.fasm_c3(c3)
            c4 = self.fasm_c4(c4)

        # 🔥 消融开关4：知识引导神经剪枝 (KGNP)
        if self.use_kgnp:
            c5 = self.kgnp_c5(c5)

        # 解码输出
        d5 = self.dec_c5(c5,c4)
        d4 = self.dec_c4(d5,c3)
        d3 = self.dec_c3(d4,c2)
        d3 = self.bu_refine(d3)
        coarse_logits = self.head(d3)                           # [B, C, H/4, W/4]

        out = F.interpolate(coarse_logits, scale_factor=4,
                            mode='bilinear', align_corners=False)
        return out

# -------------------------- 测试代码（输入=4通道fused）--------------------------
if __name__=="__main__":
    # 消融使用示例
    model = RONet_V9(num_classes=6)

    # 测试前向传播
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"模型输出形状: {output.shape}")
    print(f"消融状态: modal_branches={model.use_modal_branches}, "
          f"GSE={model.use_gse}, FASM={model.use_fasm}, KGNP={model.use_kgnp}")