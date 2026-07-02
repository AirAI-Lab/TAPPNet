"""
RONet V9 — 轻量化三创新版
1. 双轻量模态分支 + 4通道主主干 + 残差门控（防单分支退化）
2. GSE_V2：谐波响应 + 可变形偏移 + 几何混合 + 方向自适应门控（通用形状编码器）
3. SceneAdaptiveMask：场景自适应掩膜（可训练权重掩膜，抑制GSE在不同场景中的无用权重）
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


# ====================================================================
# 创新3 - SceneAdaptiveMask
# ====================================================================
# 可学习权重掩膜，抑制GSE在不同场景中的无用权重
#
# 1. Global Scene Encoder:
#    GAP -> 1x1 Conv -> ReLU -> 1x1 Conv -> Sigmoid -> ch_mask
# 2. Channel Similarity Decay:
#    cos_sim -> high_sim_decay (reduces redundant channels)
# 3. Gradient Flow Gate:
#    temperature-controlled sigmoid
# ====================================================================
class SceneAdaptiveMask(nn.Module):
    """
    场景自适应掩膜

    输入: gse_out [B,C,H,W], raw_feat [B,C,H,W]
    输出: [B,C,H,W] (残差式融合)
    """
    def __init__(self, channels):
        super().__init__()
        c = channels
        self.scene_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(c // 4, 16), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 16), c, 1),
        )
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def _channel_decay(self, x):
        B, C, H, W = x.shape
        gap = F.adaptive_avg_pool2d(x, 1).view(B, C)           # [B, C]
        gap_norm = F.normalize(gap, dim=1)                       # [B, C]
        # 余弦相似度矩阵 [B, C, C]
        sim_matrix = torch.bmm(gap_norm.unsqueeze(2),           # [B, C, 1]
                               gap_norm.unsqueeze(1))           # [B, 1, C]
        # 去掉对角线(自身相似度=1)，计算每通道与其他通道的平均相似度
        sim_abs = sim_matrix.abs()                               # [B, C, C]
        mask = 1.0 - torch.eye(C, device=x.device, dtype=x.dtype).unsqueeze(0)  # [1, C, C]
        # 每通道与其他通道的平均绝对相似度（排除自身）
        mean_sim = (sim_abs * mask).sum(dim=2) / (mask.sum(dim=2) + 1e-8)  # [B, C]
        # 相似度越高 → 衰减越强（冗余通道被抑制）
        decay = 1.0 - mean_sim
        return decay.view(B, C, 1, 1)

    def forward(self, gse_out, raw_feat):
        ch_mask = torch.sigmoid(self.scene_encoder(gse_out))
        decay = self._channel_decay(gse_out)
        temperature = torch.clamp(torch.exp(self.log_temperature), 0.1, 5.0)
        combined = ch_mask * decay
        final_mask = torch.sigmoid(combined / temperature)
        masked_gse = gse_out * final_mask
        out = raw_feat + masked_gse
        out = torch.clamp(out, -20, 20)
        out = F.relu6(out, inplace=True)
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


class ResModalGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, max(channels // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // 4, 8), 2, 1),
            nn.Sigmoid()
        )
    def forward(self, rgb_feat, ir_feat):
        w = self.attn(torch.cat([rgb_feat, ir_feat], 1))
        wr, wi = w[:, 0:1], w[:, 1:2]
        return rgb_feat * wr + ir_feat * wi


# ========================== RONet V10 ==========================
class RONet_V10(nn.Module):
    def __init__(
        self,
        num_classes=6,
        use_modal_branches: bool = True,
        use_gse: bool = True,
        use_mask: bool = True,
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()

        self.use_modal_branches = use_modal_branches
        if self.use_modal_branches:
            self.rgb_branch = LightModalBranch(in_channels=3)
            self.ir_branch = LightModalBranch(in_channels=1)
            self.gate_c2 = ResModalGate(64)
            self.gate_c3 = ResModalGate(128)
        else:
            self.rgb_branch = self.ir_branch = self.gate_c2 = self.gate_c3 = None

        self.use_gse = use_gse
        if self.use_gse:
            self.gse_c2 = GSE_V2(64)
            self.gse_c3 = GSE_V2(128)
            self.gse_c4 = GSE_V2(256)
            self.gse_c5 = GSE_V2(512)
        else:
            self.gse_c2 = self.gse_c3 = self.gse_c4 = self.gse_c5 = None

        self.use_mask = use_mask
        if self.use_mask:
            self.mask_c2 = SceneAdaptiveMask(64)
            self.mask_c3 = SceneAdaptiveMask(128)
            self.mask_c4 = SceneAdaptiveMask(256)
            self.mask_c5 = SceneAdaptiveMask(512)
        else:
            self.mask_c2 = self.mask_c3 = self.mask_c4 = self.mask_c5 = None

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
            gse_c2 = self.gse_c2(c2)
            gse_c3 = self.gse_c3(c3)
            gse_c4 = self.gse_c4(c4)
            gse_c5 = self.gse_c5(c5)

            if self.use_mask:
                c2 = self.mask_c2(gse_c2, c2)
                c3 = self.mask_c3(gse_c3, c3)
                c4 = self.mask_c4(gse_c4, c4)
                c5 = self.mask_c5(gse_c5, c5)
            else:
                c2 = gse_c2
                c3 = gse_c3
                c4 = gse_c4
                c5 = gse_c5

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
    model = RONet_V10(num_classes=6)
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"模型输出形状: {output.shape}")
    print(f"消融状态: modal_branches={model.use_modal_branches}, "
          f"GSE={model.use_gse}, Mask={model.use_mask}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params / 1e6:.2f}M")
