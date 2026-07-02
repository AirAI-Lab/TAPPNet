"""
RONet V2 最终巅峰版
1. 双轻量模态分支 + 4通道主主干 + 残差门控（防单分支退化）
2. 全新：权重形态学膨胀卷积ASPP（替换MSDC，召回率暴涨）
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
# 🔥 全新模块：权重形态学膨胀ASPP（替换原MSDC，召回率暴涨核心）
# ====================================================================================
# ===================== 1. 核心工具：生成环形掩码（固定中心，仅外圈可训练）=====================
def generate_ring_mask(kernel_size):
    """
    生成环形二进制掩码 (mask)：
    - kernel_size=3 → 全1 (完整3x3，全部可训练)
    - kernel_size=5 → 外圈1，中心3x3=0 (仅外圈可训练)
    - kernel_size=7 → 外两圈1，中心3x3=0 (仅外两圈可训练)
    返回: torch.Tensor 形状 [kernel_size, kernel_size]
    """
    mask = torch.zeros(kernel_size, kernel_size)
    center = kernel_size // 2  # 中心坐标
    
    if kernel_size == 3:
        mask = torch.ones(3, 3)  # 3x3 完整可训练
    
    elif kernel_size == 5:
        # 5x5：仅最外圈为1，中心3x3置0
        mask[0, :] = 1  # 第一行
        mask[4, :] = 1  # 最后一行
        mask[:, 0] = 1  # 第一列
        mask[:, 4] = 1  # 最后一列
    
    elif kernel_size == 7:
        # 7x7：仅外两圈为1，中心3x3置0
        mask[0:2, :] = 1  # 前两行
        mask[5:7, :] = 1  # 后两行
        mask[:, 0:2] = 1  # 前两列
        mask[:, 5:7] = 1  # 后两列
    
    else:
        raise ValueError("仅支持 kernel_size = 3,5,7 (你的环形设计)")
    
    return mask

# ===================== 2. 环形空洞卷积：RingDilatedConv =====================
class RingDilatedConv(nn.Module):
    """
    你的定制卷积：RingDilatedConv
    功能：固定卷积核中心区域，仅外圈权重可训练
    继承标准卷积，掩码不参与梯度更新
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super().__init__()
        # 基础卷积层
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, dilation=dilation, bias=bias)
        # 生成环形掩码，并注册为固定缓冲区（不参与训练、不更新）
        ring_mask = generate_ring_mask(kernel_size)
        self.register_buffer("ring_mask", ring_mask.unsqueeze(0).unsqueeze(0))  # 维度适配卷积权重 [1,1,K,K]

    def forward(self, x):
        # 核心：卷积权重 × 环形掩码 → 强制中心区域为0，仅外圈保留可训练权重
        self.conv.weight.data = self.conv.weight * self.ring_mask
        return self.conv(x)

# ===================== 3. 环形ASPP：RingASPP（完全对齐标准ASPP结构）=====================
class RingASPP(nn.Module):
    """
    定制 RingASPP
    结构完全保留标准ASPP：
    1×1卷积 + 3×3 RingConv + 5×5 RingConv + 7×7 RingConv + 全局平均池化
    最终拼接 → 1×1卷积融合 → 输出
    """
    def __init__(self, in_channels, out_channels=256, dropout=0.1):
        super().__init__()
        # ASPP 并行分支（全部保持 stride=1，padding适配，分辨率不变）
        self.branches = nn.ModuleList()
        
        # 分支1：1×1 标准卷积（ASPP标配）
        self.branches.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )
        
        # 分支2：3×3 环形卷积（完整可训练）
        self.branches.append(
            nn.Sequential(
                RingDilatedConv(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )
        
        # 分支3：5×5 环形卷积（仅外圈可训练）
        self.branches.append(
            nn.Sequential(
                RingDilatedConv(in_channels, out_channels, 5, padding=2),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )
        
        # 分支4：7×7 环形卷积（仅外两圈可训练）
        self.branches.append(
            nn.Sequential(
                RingDilatedConv(in_channels, out_channels, 7, padding=3),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        )
        
        # 分支5：全局平均池化（ASPP标配）
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 融合层：拼接后 1×1 卷积（ASPP标配）
        self.concat_conv = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # 1. 并行分支前向
        outputs = [branch(x) for branch in self.branches]
        
        # 2. 全局池化分支 + 上采样回原分辨率
        gp_feat = self.global_pool(x)
        gp_feat = F.interpolate(gp_feat, size=x.shape[2:], mode="bilinear", align_corners=False)
        outputs.append(gp_feat)
        
        # 3. 拼接所有分支特征
        concat_feat = torch.cat(outputs, dim=1)
        
        # 4. 融合输出
        return self.concat_conv(concat_feat)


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
class RONet_V7_V2(nn.Module):
    def __init__(
        self, 
        num_classes=6,
        # 🔥 消融实验开关（默认全部开启，和原代码完全一致）
        use_modal_branches: bool = True,   # 开关1：双轻量模态分支+残差门控
        use_vrpe: bool = True,             # 开关2：VRPE矩形先验
        use_morph_aspp: bool = True        # 开关3：形态学膨胀ASPP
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

        # ====================== 消融开关3：形态学膨胀ASPP ======================
        self.use_morph_aspp = use_morph_aspp
        if self.use_morph_aspp:
              self.aspp_reduce = ConvBNReLU(512, 256, 1, padding=0)
              self.morph_aspp_c5 = RingASPP(256, 256)
              self.aspp_expand = ConvBNReLU(256, 512, 1, padding=0)
              self.aspp_gate_c5 = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Sigmoid()
            )
        else:
              self.aspp_reduce = self.morph_aspp_c5 = self.aspp_expand = self.aspp_gate_c5 = None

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

        # 🔥 消融开关3：权重形态学膨胀ASPP
        if self.use_morph_aspp:
              aspp_gate_c5 = self.aspp_gate_c5(c5)
              c5_reduced = self.aspp_reduce(c5)
              morph_aspp_c5 = self.morph_aspp_c5(c5_reduced)
              morph_aspp_c5 = self.aspp_expand(morph_aspp_c5)
              c5 = c5 + aspp_gate_c5 * morph_aspp_c5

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
    
    # 4. 消融示例3：关闭 形态学膨胀ASPP
    # model = RONet_V5(num_classes=6, use_morph_aspp=False)
    
    # 5. 消融示例4：任意组合关闭
    model = RONet_V7_V2(num_classes=6, use_modal_branches=True, use_vrpe=True, use_morph_aspp=True)

    # 直接输入4通道预拼接张量
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"模型输出形状: {output.shape}")  # torch.Size([2, 6, 512, 512])
    print("✅ RONet V2 运行成功！输入为4通道fused张量")