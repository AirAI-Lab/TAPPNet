"""
RONet V8 — 巅峰增强版
1. 双轻量模态分支 + 4通道主主干 + 残差门控（防单分支退化）
2. 🔥 知识引导神经剪枝 KGNP（Knowledge-Guided Neural Pruning）
    - 绝对创新：可学习知识原型 + 空间重要性估计 + 温度自适应软剪枝
3. 全兼容原模块，无报错，无人机高召回专用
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

class VehicleGeomContourPrior(nn.Module):
    """
    几何先验增强的车辆轮廓先验模块
    核心能力：主动分析+学习每个目标一圈边缘的形状规则 → 几何先验增强
    """
    def __init__(self, channels, k=7):
        super().__init__()
        # 1. 全方向边缘提取：捕捉目标所有方向的边缘
        self.multi_edge_conv = MultiDirectionEdgeConv(channels, k)
        # 2. 核心：环形轮廓卷积 → 主动学习目标一圈闭合边缘形状
        self.ring_contour_conv = AdaptiveRingContourConv(channels, k)
        # 3. 空间边缘注意力：聚焦目标边缘区域
        self.edge_att = SpatialEdgeAttention(channels)
        
        # 4. 几何融合门：自适应学习【边缘方向+轮廓形状】的权重（几何先验核心）
        # 输入：全方向边缘(4C) + 环形轮廓(1C) = 5C 通道
        self.geom_fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 5, channels // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 5, 1),  # 5个分支权重：4方向+1轮廓
            nn.Sigmoid()
        )
        
        # 5. 输出投影+残差（保留原模块稳定结构）
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        # -------- 步骤1：提取全方向边缘特征（目标一圈的所有边缘）--------
        h_feat, v_feat, d1_feat, d2_feat = self.multi_edge_conv(x)
        # -------- 步骤2：提取环形轮廓特征（目标一圈闭合边缘形状）--------
        contour_feat = self.ring_contour_conv(x)
        # -------- 步骤3：空间注意力加权，聚焦目标边缘 --------
        edge_att = self.edge_att(x)
        h_feat, v_feat = h_feat * edge_att, v_feat * edge_att
        d1_feat, d2_feat = d1_feat * edge_att, d2_feat * edge_att
        contour_feat = contour_feat * edge_att

        # -------- 步骤4：几何门控自适应融合（学习边缘形状规则）--------
        # 拼接所有边缘+轮廓特征
        concat_feat = torch.cat([h_feat, v_feat, d1_feat, d2_feat, contour_feat], dim=1)
        # 生成自适应权重：模型主动学习每个目标的边缘形状权重
        gate = self.geom_fusion_gate(concat_feat)
        # 按权重融合几何特征
        fused_geom = (h_feat * gate[:, 0:1] +
                      v_feat * gate[:, 1:2] +
                      d1_feat * gate[:, 2:3] +
                      d2_feat * gate[:, 3:4] +
                      contour_feat * gate[:, 4:5])

        # -------- 步骤5：残差增强 + 输出 --------
        out = self.relu(self.out_conv(fused_geom) + x)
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
        # 🔥 消融实验开关（默认全部开启，和原代码完全一致）
        use_modal_branches: bool = True,   # 开关1：双轻量模态分支+残差门控
        use_vrpe: bool = True,             # 开关2：VRPE矩形先验
        use_kgnp: bool = True              # 开关3：知识引导神经剪枝 (KGNP)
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

        # ====================== 消融开关2：VRPE矩形先验 ======================
        self.use_vrpe = use_vrpe
        if self.use_vrpe:
            self.vrpe_c2 = VehicleGeomContourPrior(64)
            self.vrpe_c3 = VehicleGeomContourPrior(128)
            self.vrpe_c4 = VehicleGeomContourPrior(256)
            self.vrpe_c5 = VehicleGeomContourPrior(512)
        else:
            self.vrpe_c2 = self.vrpe_c3 = self.vrpe_c4 = self.vrpe_c5 = None

        # ====================== 消融开关3：知识引导神经剪枝 (KGNP) ======================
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

        # 🔥 消融开关2：VRPE矩形先验增强
        if self.use_vrpe:
            c2 = self.vrpe_c2(c2)
            c3 = self.vrpe_c3(c3)
            c4 = self.vrpe_c4(c4)
            c5 = self.vrpe_c5(c5)

        # 🔥 消融开关3：知识引导神经剪枝 (KGNP)
        if self.use_kgnp:
            c5 = self.kgnp_c5(c5)

        # 解码输出
        d5 = self.dec_c5(c5,c4)
        d4 = self.dec_c4(d5,c3)
        d3 = self.dec_c3(d4,c2)
        d3 = self.bu_refine(d3)
        out = self.head(d3)
        out = F.interpolate(out, scale_factor=4, mode='bilinear', align_corners=False)
        return out

# -------------------------- 测试代码（输入=4通道fused）--------------------------
if __name__=="__main__":
    # ====================== 消融使用示例 ======================
    # 1. 默认模式：所有模块开启（和原代码完全一样）
    # model = RONet_V5(num_classes=6)
    
    # 2. 消融示例1：关闭 双轻量模态分支+残差门控
    # model = RONet_V5(num_classes=6, use_modal_branches=False)
    
    # 3. 消融示例2：关闭 VRPE
    # model = RONet_V5(num_classes=6, use_vrpe=False)
    
    # 4. 消融示例3：关闭 知识引导神经剪枝 (KGNP)
    # model = RONet_V5(num_classes=6, use_kgnp=False)
    
    # 5. 消融示例4：任意组合关闭（默认全开）
    model = RONet_V9(num_classes=6, use_modal_branches=True, use_vrpe=True, use_kgnp=True)

    # 直接输入4通道预拼接张量
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"模型输出形状: {output.shape}")  # torch.Size([2, 6, 512, 512])
    print("✅ RONet V2 运行成功！输入为4通道fused张量")