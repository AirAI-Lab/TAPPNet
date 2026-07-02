"""
RONet V11 — 轻量化三创新版 + 跨上下文交互增强
1. 双轻量模态分支 + 4通道主主干 + 残差门控（防单分支退化）
2. GSE_V2：谐波响应 + 可变形偏移 + 几何混合 + 方向自适应门控（通用形状编码器）
3. SceneAdaptiveMask：场景自适应掩膜（可训练权重掩膜，抑制GSE在不同场景中的无用权重）
4. [NEW] CrossScaleAttention：双向跨尺度特征交互，打破层级隔离
5. [NEW] Enhanced ModalGate：通道+空间双注意力门控，增强RGB/IR空间交互
6. [NEW] AttDecoderBlock：注意力加权跳跃融合解码器，选择性融合encoder特征
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ========================== 基础模块 ==========================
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

def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
    layers = [block(in_ch, out_ch, stride, dilation)]
    for _ in range(1, num_blocks):
        layers.append(block(out_ch * block.expansion, out_ch, 1, dilation))
    return nn.Sequential(*layers)


# ========================== 跨上下文交互模块 ==========================
class CrossScaleAttention(nn.Module):
    """
    双向跨尺度特征交互模块 (Cross-Scale Attention)

    核心问题: 原始V11中GSE在c2/c3/c4/c5上各自独立处理，
    深层语义信息无法传递到浅层，浅层细节也无法补充到深层。

    解决方案:
    1. Top-Down Path: 深层语义向浅层广播（c5→c4→c3→c2），
       通过空间注意力门控选择性传递。
    2. Bottom-Up Path: 浅层细节向深层回传（c2→c3→c4→c5），
       通过通道注意力门控选择性增强。
    """
    def __init__(self, channels_list):
        super().__init__()
        # channels_list = [c2_ch, c3_ch, c4_ch, c5_ch]
        n = len(channels_list)

        # --- Top-Down: 深层→浅层的通道对齐 + 空间注意力门控 ---
        self.td_align = nn.ModuleList()
        self.td_gate = nn.ModuleList()
        for i in range(n - 1):
            deep_ch = channels_list[i + 1]
            shallow_ch = channels_list[i]
            self.td_align.append(nn.Sequential(
                nn.Conv2d(deep_ch, shallow_ch, 1, bias=False),
                nn.BatchNorm2d(shallow_ch),
            ))
            self.td_gate.append(nn.Sequential(
                nn.Conv2d(shallow_ch * 2, 1, 7, padding=3, bias=False),
                nn.Sigmoid()
            ))

        # --- Bottom-Up: 浅层→深层的通道对齐 + 通道注意力 ---
        self.bu_align = nn.ModuleList()
        self.bu_gate = nn.ModuleList()
        for i in range(1, n):
            shallow_ch = channels_list[i - 1]
            deep_ch = channels_list[i]
            self.bu_align.append(nn.Sequential(
                nn.Conv2d(shallow_ch, deep_ch, 1, bias=False),
                nn.BatchNorm2d(deep_ch),
            ))
            self.bu_gate.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(deep_ch * 2, max(deep_ch // 4, 16), 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(deep_ch // 4, 16), deep_ch, 1),
                nn.Sigmoid()
            ))

        self.relu = nn.ReLU6(inplace=True)

    def forward(self, features):
        c2, c3, c4, c5 = features
        levels = [c2, c3, c4, c5]

        # === Top-Down: c5→c4→c3→c2 ===
        td = [None] * 4
        td[3] = levels[3]
        for i in range(2, -1, -1):
            aligned = self.td_align[i](td[i + 1])
            # 对齐空间尺寸: 深层上采样到浅层尺寸
            aligned = F.interpolate(aligned, size=levels[i].shape[2:],
                                    mode='bilinear', align_corners=False)
            attn = self.td_gate[i](torch.cat([levels[i], aligned], dim=1))
            td[i] = levels[i] + aligned * attn
            td[i] = torch.clamp(td[i], -20, 20)
            td[i] = self.relu(td[i])

        # === Bottom-Up: c2→c3→c4→c5 ===
        bu = [None] * 4
        bu[0] = td[0]
        for i in range(1, 4):
            aligned = self.bu_align[i - 1](bu[i - 1])
            # 对齐空间尺寸: 浅层下采样到深层尺寸
            aligned = F.interpolate(aligned, size=td[i].shape[2:],
                                    mode='bilinear', align_corners=False)
            attn = self.bu_gate[i - 1](torch.cat([td[i], aligned], dim=1))
            bu[i] = td[i] + aligned * attn
            bu[i] = torch.clamp(bu[i], -20, 20)
            bu[i] = self.relu(bu[i])

        return bu[0], bu[1], bu[2], bu[3]


# ========================== 解码器 ==========================
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.refine = nn.Sequential(ConvBNReLU(out_ch * 2, out_ch, 3, padding=1), ConvBNReLU(out_ch, out_ch, 3, padding=1))
    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:], mode='bilinear', align_corners=False)
        return self.refine(torch.cat([x_up, self.conv_skip(skip)], 1))


class AttDecoderBlock(nn.Module):
    """
    注意力加权跳跃融合解码器 (Attention-Guided Skip Decoder)

    在原始DecoderBlock的skip融合基础上，增加通道注意力机制，
    让解码器自动学习"融合多少skip特征"。
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.skip_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch * 2, max(out_ch // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(out_ch // 4, 8), out_ch, 1),
            nn.Sigmoid()
        )
        self.refine = nn.Sequential(
            ConvBNReLU(out_ch * 2, out_ch, 3, padding=1),
            ConvBNReLU(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:], mode='bilinear', align_corners=False)
        skip_w = self.conv_skip(skip)
        attn = self.skip_attn(torch.cat([x_up, skip_w], dim=1))
        skip_w = skip_w * attn
        return self.refine(torch.cat([x_up, skip_w], dim=1))


# ====================================================================
# 创新2 - GSE_V2 (Generalized Shape Encoder V2)
# ====================================================================
# 超级轻量 + 创新极强的形状编码器，四大创新子模块：
#
# RHF - Harmonic Response Head:
#   模拟目标的频域谐波特征，3通道级联滤波器覆盖低/中/高频。
#   低频 -> 整体轮廓；中频 -> 内部结构；高频 -> 边缘毛刺。
#
# GME - Geometric Motion Engine:
#   模拟目标的2D空间变形能力。3x3可变形偏移 -> grid_sample
#   适应不规则/弯曲/旋转目标的几何轮廓。
#
# DASG - Direction-Adaptive Shape Gating:
#   H/V/D1/D2四方向边缘卷积 -> concat -> 通道注意力加权。
#   自动判断目标朝向，分配边缘权重。
#
# 几何混合器 (Geometric Mixer):
#   将RHF + GME + DASG三分支特征进行channel-mixing。
#   轻量1x1 conv -> BN，输出与输入同维残差融合。
# ====================================================================
class GSE_V2(nn.Module):
    """
    超级轻量 + 创新极强的通用形状编码器

    输入: [B, C, H, W]
    输出: [B, C, H, W] (残差式)

    RHF: 谐波响应 (3-cascade depthwise)
    GME: 可变形几何偏移 (3x3 offset -> grid_sample)
    DASG: 方向自适应形状门控 (H/V/D1/D2 + attn)
    几何混合器: 1x1 mix -> BN -> 残差融合
    """
    def __init__(self, channels, k=3):
        super().__init__()
        c = channels
        pad = k // 2

        # ---------- RHF: Harmonic Response Head ----------
        self.rhf = nn.Sequential(
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
        )

        # ---------- GME: Geometric Motion Engine ----------
        self.gme_offset = nn.Sequential(
            nn.Conv2d(c, c // 4, 1, bias=False),
            nn.BatchNorm2d(c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 4, 2, k, padding=pad),
        )
        self.gme_conv = nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False)
        self.gme_bn = nn.BatchNorm2d(c)

        # ---------- DASG: Direction-Adaptive Shape Gating ----------
        self.dash_h = nn.Sequential(
            nn.Conv2d(c, c, (1, 7), padding=(0, 3), groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True))
        self.dash_v = nn.Sequential(
            nn.Conv2d(c, c, (7, 1), padding=(3, 0), groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True))
        self.dash_d1 = nn.Sequential(
            nn.Conv2d(c, c, (5, 5), padding=2, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True))
        self.dash_d2 = nn.Sequential(
            nn.Conv2d(c, c, (5, 5), padding=2, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True))
        self.dash_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(c // 4, 16), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 16), 4, 1),
            nn.Sigmoid()
        )

        # ---------- Geometric Mixer ----------
        self.geo_mix = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def _deform_forward(self, x):
        B, C, H, W = x.shape
        offset = self.gme_offset(x)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
            indexing='ij'
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
        offset_norm = offset.permute(0, 2, 3, 1) / torch.tensor(
            [W, H], device=x.device, dtype=x.dtype
        ).view(1, 1, 1, 2) * 2.0
        offset_norm = torch.clamp(offset_norm, -0.5, 0.5)
        x_deformed = F.grid_sample(
            x, base_grid + offset_norm,
            mode='bilinear', padding_mode='zeros', align_corners=False
        )
        out = self.gme_conv(x_deformed)
        return F.relu6(self.gme_bn(out), inplace=True)

    def forward(self, x):
        rhf_feat = self.rhf(x)
        gme_feat = self._deform_forward(x)

        h_feat = self.dash_h(x)
        v_feat = self.dash_v(x)
        d1_feat = self.dash_d1(x)
        d2_feat = self.dash_d2(x)
        stacked = torch.stack([h_feat, v_feat, d1_feat, d2_feat], dim=0)
        attn = self.dash_attn(x)
        dash_feat = (stacked * attn.view(4, -1, 1, 1, 1)).sum(dim=0)

        mix = self.geo_mix(torch.cat([rhf_feat, gme_feat, dash_feat], dim=1))
        out = x + mix
        out = torch.clamp(out, -20, 20)
        out = self.relu(out)
        return out


# ========================== 主干网络 ==========================
class Main4ChBackbone(nn.Module):
    """轻量化4通道主主干"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(4, 32, 3, 2, 1),
            ConvBNReLU(32, 32, 3, 1, 1),
            ConvBNReLU(32, 64, 3, 1, 1),
        )
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = _make_layer(BasicBlock, 64, 64, 2, 1)
        self.layer2 = _make_layer(BasicBlock, 64, 128, 3, 2)
        self.layer3 = _make_layer(BasicBlock, 128, 256, 4, 2)
        self.layer4 = _make_layer(BasicBlock, 256, 512, 2, 1, 2)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


class LightModalBranch(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, 32, 3, 2, 1),
            ConvBNReLU(32, 32, 3, 1, 1),
            ConvBNReLU(32, 64, 3, 1, 1),
        )
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = _make_layer(BasicBlock, 64, 64, 2, 1)
        self.layer2 = _make_layer(BasicBlock, 64, 128, 3, 2)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c3 = self.layer2(c2)
        return c2, c3


class EnhancedModalGate(nn.Module):
    """
    增强版模态门控 (Channel + Spatial Dual Attention Gate)

    原始ResModalGate仅使用全局平均池化做通道注意力，
    RGB和IR之间缺少空间维度的交互。

    改进:
    1. 通道注意力 (原版): 全局池化 → MLP → 2通道权值
    2. [NEW] 空间注意力: 差值+和值 → 7x7 conv → 空间掩膜
    3. 双注意力融合: channel_weight × spatial_mask × feature
    """
    def __init__(self, channels):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, max(channels // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // 4, 8), 2, 1),
            nn.Sigmoid()
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, rgb_feat, ir_feat):
        combined = torch.cat([rgb_feat, ir_feat], dim=1)
        w = self.channel_attn(combined)
        wr, wi = w[:, 0:1], w[:, 1:2]
        rgb_gated = rgb_feat * wr
        ir_gated = ir_feat * wi

        diff = torch.abs(rgb_feat - ir_feat)
        summ = rgb_feat + ir_feat
        spatial_map = torch.cat([diff.mean(dim=1, keepdim=True),
                                 summ.mean(dim=1, keepdim=True)], dim=1)
        spatial_mask = self.spatial_attn(spatial_map)

        out = (rgb_gated + ir_gated) * spatial_mask
        return out


# ResModalGate 保留为消融兼容接口
ResModalGate = EnhancedModalGate


# ========================== RONet V11 (跨上下文交互增强版) ==========================
class RONet_V11(nn.Module):
    def __init__(
        self,
        num_classes=6,
        use_modal_branches: bool = True,
        use_gse: bool = True,
        use_cross_scale: bool = True,       # [NEW] 跨尺度交互
        use_att_decoder: bool = True,       # [NEW] 注意力解码器
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()

        # --- 模态分支 ---
        self.use_modal_branches = use_modal_branches
        if self.use_modal_branches:
            self.rgb_branch = LightModalBranch(in_channels=3)
            self.ir_branch = LightModalBranch(in_channels=1)
            self.gate_c2 = EnhancedModalGate(64)
            self.gate_c3 = EnhancedModalGate(128)
        else:
            self.rgb_branch = self.ir_branch = self.gate_c2 = self.gate_c3 = None

        # --- GSE ---
        self.use_gse = use_gse
        if self.use_gse:
            self.gse_c2 = GSE_V2(64)
            self.gse_c3 = GSE_V2(128)
            self.gse_c4 = GSE_V2(256)
            self.gse_c5 = GSE_V2(512)
        else:
            self.gse_c2 = self.gse_c3 = self.gse_c4 = self.gse_c5 = None

        # --- [NEW] 跨尺度交互 ---
        self.use_cross_scale = use_cross_scale
        if self.use_cross_scale:
            self.cross_scale = CrossScaleAttention([64, 128, 256, 512])
        else:
            self.cross_scale = None

        # --- 解码器 ---
        self.use_att_decoder = use_att_decoder
        if self.use_att_decoder:
            self.dec_c5 = AttDecoderBlock(512, 256, 256)
            self.dec_c4 = AttDecoderBlock(256, 128, 128)
            self.dec_c3 = AttDecoderBlock(128, 64, 64)
        else:
            self.dec_c5 = DecoderBlock(512, 256, 256)
            self.dec_c4 = DecoderBlock(256, 128, 128)
            self.dec_c3 = DecoderBlock(128, 64, 64)

        self.bu_refine = nn.Sequential(ConvBNReLU(64, 64, 3, padding=1), nn.Conv2d(64, 64, 3, padding=1))
        self.head = nn.Sequential(ConvBNReLU(64, 32, 3, padding=1), nn.Conv2d(32, num_classes, 1))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, fused):
        rgb = fused[:, 0:3, :, :]
        ir = fused[:, 3:4, :, :]

        c2, c3, c4, c5 = self.main_backbone(fused)

        if self.use_modal_branches:
            c2_r, c3_r = self.rgb_branch(rgb)
            c2_i, c3_i = self.ir_branch(ir)
            c2 = c2 + self.gate_c2(c2_r, c2_i)
            c3 = c3 + self.gate_c3(c3_r, c3_i)

        if self.use_gse:
            c2 = self.gse_c2(c2)
            c3 = self.gse_c3(c3)
            c4 = self.gse_c4(c4)
            c5 = self.gse_c5(c5)

        # [NEW] 跨尺度双向交互: 打破c2/c3/c4/c5的层级隔离
        if self.use_cross_scale:
            c2, c3, c4, c5 = self.cross_scale((c2, c3, c4, c5))

        d5 = self.dec_c5(c5, c4)
        d4 = self.dec_c4(d5, c3)
        d3 = self.dec_c3(d4, c2)
        d3 = self.bu_refine(d3)
        coarse_logits = self.head(d3)

        out = F.interpolate(coarse_logits, scale_factor=4,
                            mode='bilinear', align_corners=False)
        return out


# ========================== 测试代码 ==========================
if __name__ == "__main__":
    model = RONet_V11(num_classes=6)
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"模型输出形状: {output.shape}")
    print(f"消融状态: modal_branches={model.use_modal_branches}, "
          f"GSE={model.use_gse}, Mask={model.use_mask}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params / 1e6:.2f}M")
