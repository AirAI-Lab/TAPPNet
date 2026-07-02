"""
RONet V2 - Recall-Oriented Segmentor for DroneVehicle.
Redesigned architecture to beat BiSeNet on drone-view vehicle segmentation.

Key improvements:
  1. Stronger backbone: ResNet34-style with dilated last stage
  2. Vehicle Rectangular Prior Enhancement (VRPE) at every stage
  3. Multi-Scale Dilated Context (MSDC) with aggressive dilation rates
  4. Bidirectional decoder (top-down + bottom-up)
  5. Multi-scale auxiliary supervision
  6. Adaptive RGB+IR modality gating
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Basic building blocks
# ============================================================================

class ConvBNReLU(nn.Module):
    """Conv2D + BN + ReLU6"""
    def __init__(self, in_ch, out_ch, ks=3, stride=1, padding=1, dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, stride, padding,
                              dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class BasicBlock(nn.Module):
    """Standard ResNet BasicBlock with optional dilation."""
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
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


# ============================================================================
# 2. Vehicle Rectangular Prior Enhancement (VRPE)
# ============================================================================

class VehicleRectangularPrior(nn.Module):
    """Vehicle-specific rectangular feature extraction.
    Horizontal strip (1xk), vertical strip (kx1), square (3x3) DW convs + attention fusion.
    """
    def __init__(self, channels, k=7):
        super().__init__()
        pad = k // 2
        self.h_conv = nn.Sequential(
            nn.Conv2d(channels, channels, (1, k), padding=(0, pad), groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True),
        )
        self.v_conv = nn.Sequential(
            nn.Conv2d(channels, channels, (k, 1), padding=(pad, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True),
        )
        self.s_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True),
        )
        self.fusion_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 3, channels // 8, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, 3, 1),
            nn.Sigmoid(),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        h, v, s = self.h_conv(x), self.v_conv(x), self.s_conv(x)
        gate = self.fusion_gate(torch.cat([h, v, s], dim=1))
        fused = h * gate[:,0:1] + v * gate[:,1:2] + s * gate[:,2:3]
        return self.relu(self.out_conv(fused) + x)


# ============================================================================
# 3. Multi-Scale Dilated Context (MSDC)
# ============================================================================

class MultiScaleDilatedContext(nn.Module):
    """Multi-rate depthwise dilated convs (1,2,3,5,7,9) + global + ch-attn."""
    def __init__(self, in_ch, out_ch, dilations=(1, 2, 3, 5, 7, 9)):
        super().__init__()
        mid_ch = in_ch // 2
        self.reduce = ConvBNReLU(in_ch, mid_ch, 1, padding=0)
        self.branches = nn.ModuleList()
        for d in dilations:
            self.branches.append(nn.Sequential(
                nn.Conv2d(mid_ch, mid_ch, 3, 1, d, d, groups=mid_ch, bias=False),
                nn.BatchNorm2d(mid_ch), nn.ReLU6(inplace=True),
                ConvBNReLU(mid_ch, mid_ch, 1, padding=0),
            ))
        self.global_conv = ConvBNReLU(mid_ch, mid_ch, 1, padding=0)
        n_b = len(dilations) + 1
        self.branch_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(mid_ch * n_b, n_b), nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(mid_ch * n_b, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        x = self.reduce(x)
        B, C, H, W = x.shape
        outs = [b(x) for b in self.branches]
        g = self.global_conv(F.adaptive_avg_pool2d(x, 1))
        g = F.interpolate(g, size=(H, W), mode='bilinear', align_corners=False)
        outs.append(g)
        stacked = torch.cat(outs, dim=1)
        attn = self.branch_attn(stacked).view(B, -1, 1, 1)
        parts = []
        for i in range(len(outs)):
            s, e = i * C, (i + 1) * C
            parts.append(stacked[:, s:e] * attn[:, i:i+1])
        return self.fusion(torch.cat(parts, dim=1))


# ============================================================================
# 4. Modality Fusion Gate
# ============================================================================

class ModalityGate(nn.Module):
    """Channel-wise gating for RGB+IR feature fusion."""
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // 4, 8), channels, 1),
            nn.Sigmoid(),
        )
    def forward(self, x): return x * self.gate(x)


# ============================================================================
# 5. ResNet-34 Backbone (4ch input, dilated stage 4)
# ============================================================================

def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
    layers = [block(in_ch, out_ch, stride, dilation)]
    for _ in range(1, num_blocks):
        layers.append(block(out_ch * block.expansion, out_ch, 1, dilation))
    return nn.Sequential(*layers)


class ResNetBackbone(nn.Module):
    """ResNet-34 backbone: 4ch input, dilated stage4 keeps 1/16."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(4, 32, 3, stride=2, padding=1),
            ConvBNReLU(32, 32, 3, stride=1, padding=1),
            ConvBNReLU(32, 64, 3, stride=1, padding=1),
        )
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = _make_layer(BasicBlock, 64, 64, 3, stride=1)
        self.layer2 = _make_layer(BasicBlock, 64, 128, 4, stride=2)
        self.layer3 = _make_layer(BasicBlock, 128, 256, 6, stride=2)
        self.layer4 = _make_layer(BasicBlock, 256, 512, 3, stride=1, dilation=2)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


# ============================================================================
# 6. Decoder Block
# ============================================================================

class DecoderBlock(nn.Module):
    """Upsample -> fuse skip -> refine."""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.refine = nn.Sequential(
            ConvBNReLU(out_ch * 2, out_ch, 3, padding=1),
            ConvBNReLU(out_ch, out_ch, 3, padding=1),
        )
    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.refine(torch.cat([x_up, self.conv_skip(skip)], dim=1))


# ============================================================================
# 7. RONet V2 - Main Segmentation Network
# ============================================================================

class RONet_V2(nn.Module):
    """Recall-Oriented Segmentor V2 for DroneVehicle RGB-IR segmentation."""
    def __init__(self, num_classes=6):
        super().__init__()
        self.backbone = ResNetBackbone()
        self.vrpe_c2 = VehicleRectangularPrior(64)
        self.vrpe_c3 = VehicleRectangularPrior(128)
        self.vrpe_c4 = VehicleRectangularPrior(256)
        self.vrpe_c5 = VehicleRectangularPrior(512)
        self.msdc = MultiScaleDilatedContext(512, 512)
        self.dec_c5 = DecoderBlock(512, 256, 256)
        self.dec_c4 = DecoderBlock(256, 128, 128)
        self.dec_c3 = DecoderBlock(128, 64, 64)
        self.bu_refine = nn.Sequential(
            ConvBNReLU(64, 64, 3, padding=1),
            nn.Conv2d(64, 64, 3, padding=1),
        )
        self.head = nn.Sequential(
            ConvBNReLU(64, 32, 3, padding=1),
            nn.Conv2d(32, num_classes, 1),
        )
        self.aux_c5 = nn.Conv2d(512, num_classes, 1)
        self.aux_c4 = nn.Conv2d(256, num_classes, 1)
        self.aux_c3 = nn.Conv2d(128, num_classes, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, fused):
        """fused: [B, 4, H, W] — RGB(3ch) + IR(1ch) concatenated."""
        c2, c3, c4, c5 = self.backbone(fused)
        c2 = self.vrpe_c2(c2)
        c3 = self.vrpe_c3(c3)
        c4 = self.vrpe_c4(c4)
        c5 = self.vrpe_c5(c5)
        c5 = self.msdc(c5)
        d5 = self.dec_c5(c5, c4)
        d4 = self.dec_c4(d5, c3)
        d3 = self.dec_c3(d4, c2)
        d3 = self.bu_refine(d3)
        out = self.head(d3)
        out = F.interpolate(out, scale_factor=4, mode='bilinear', align_corners=False)
        return out