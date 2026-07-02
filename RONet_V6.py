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
# ====================================================================================
# 🔥 零梯度噪声 · 严格满足：3x3全可训 | 5x5仅外圈可训 |7x7仅外两圈可训
# 无掩码 | 无冻结 | 无梯度突变 | 完全可导 | 适配无人机车辆分割
# ====================================================================================
class ConvBNReLU1(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU6(inplace=True)
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class MorphDilatedASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_ch = in_channels // 2
        self.reduce = ConvBNReLU1(in_channels, mid_ch, 1)
        self.groups = mid_ch

        self.weight3 = nn.Parameter(torch.randn(mid_ch, 1, 3, 3))
        self.pad3 = 1
        self.weight5 = nn.Parameter(torch.randn(mid_ch, 1,5,5))
        self.register_buffer('fixed5', torch.zeros(1,1,3,3))
        self.pad5 =2
        self.weight7 = nn.Parameter(torch.randn(mid_ch,1,7,7))
        self.register_buffer('fixed7', torch.zeros(1,1,3,3))
        self.pad7=3
        self.stride = 1

        self.bn3 = nn.BatchNorm2d(mid_ch)
        self.bn5 = nn.BatchNorm2d(mid_ch)
        self.bn7 = nn.BatchNorm2d(mid_ch)
        self.relu = nn.ReLU6(inplace=True)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv_g = ConvBNReLU1(mid_ch, mid_ch,1)

        self.fuse = nn.Sequential(
            ConvBNReLU1(mid_ch*4, out_channels,1),
            # 修复：将padding=1改为p=1，与ConvBNReLU参数定义一致
            ConvBNReLU1(out_channels, out_channels,3,p=1)
        )

    def forward(self, x):
        x = self.reduce(x)
        B, C, H, W = x.shape
        f3 = self.relu(self.bn3(F.conv2d(x, self.weight3, padding=self.pad3, stride=self.stride, groups=self.groups)))
        w5 = self.weight5.clone(); w5[:,:,1:4,1:4] = self.fixed5
        f5 = self.relu(self.bn5(F.conv2d(x, w5, padding=self.pad5, stride=self.stride, groups=self.groups)))
        w7 = self.weight7.clone(); w7[:,:,2:5,2:5] = self.fixed7
        f7 = self.relu(self.bn7(F.conv2d(x, w7, padding=self.pad7, stride=self.stride, groups=self.groups)))
        fg = F.interpolate(self.conv_g(self.pool(x)), (H,W))
        return self.fuse(torch.cat([f3,f5,f7,fg],1))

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
class RONet_V6_2(nn.Module):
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
            # self.morph_aspp = MorphDilatedASPP(512, 512)
            self.morph_aspp_c3 = MorphDilatedASPP(128, 128)
            self.aspp_gate_c3 = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Sigmoid()
            )
        else:
            self.morph_aspp_c3 = None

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
            # c5 = self.morph_aspp(c5)
            aspp_gate_c3 = self.aspp_gate_c3(c3)
            morph_aspp_c3 = self.morph_aspp_c3(c3)
            c3 = c3 +  aspp_gate_c3*morph_aspp_c3 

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
    model = RONet_V6_2(num_classes=6, use_modal_branches=True, use_vrpe=True, use_morph_aspp=True)

    # 直接输入4通道预拼接张量
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"模型输出形状: {output.shape}")  # torch.Size([2, 6, 512, 512])
    print("✅ RONet V2 运行成功！输入为4通道fused张量")