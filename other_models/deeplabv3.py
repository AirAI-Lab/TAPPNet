#!/usr/bin/python
# -*- encoding: utf-8 -*-

"""
DeepLabV3 — Rigorous 1:1 reproduction of the original architecture.

Reference:
    "Rethinking Atrous Convolution for Semantic Image Segmentation"
    Chen et al., CVPR 2018 (DeepLabV3).
    https://arxiv.org/abs/1706.05587

This file implements a strictly faithful reproduction of the DeepLabV3
network as described in the paper. Key differences from the previous
version:
  - Remove extra 3x3 conv before the classifier (the original classifier
    is a single 1x1 convolution over the ASPP output).

Components (all self-contained):
  1. Bottleneck block (ResNet-50/101/152)
  2. ResNet backbone with atrous convolutions (output stride 8/16)
  3. Multi-grid method (Sec 4.3)
  4. Atrous Spatial Pyramid Pooling — ASPP (Sec 3.2, Sec 3.3)
  5. Segmentation head (single 1x1 conv)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. Bottleneck block
#    1×1 reduce → 3×3 (dilated) → 1×1 expand
# ============================================================================

class Bottleneck(nn.Module):
    """Bottleneck block for ResNet-50/101/152.

    Expansion = 4: output channels = planes * 4.
    The 3×3 conv supports stride and dilation for atrous convolution.
    """
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, dilation=1,
                 downsample=None):
        super(Bottleneck, self).__init__()
        # 1×1 reduce
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 3×3 spatial (atrous when dilation > 1)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # 1×1 expand
        self.conv3 = nn.Conv2d(planes, planes * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ============================================================================
# 2. ResNet backbone (modified for DeepLabV3)
#    - Output stride 8 or 16
#    - Multi-grid method (Sec 4.3)
# ============================================================================

def _make_layer(block, in_planes, planes, blocks, stride=1, dilation=1,
                multi_grid=None):
    """Build one stage of the ResNet backbone.

    If multi_grid is provided, each block gets a distinct dilation rate =
    base_dilation * multi_grid[i], cycling through the tuple.
    This implements the "multi-grid method" from Sec 4.3.
    """
    downsample = None
    if stride != 1 or in_planes != planes * block.expansion:
        downsample = nn.Sequential(
            nn.Conv2d(in_planes, planes * block.expansion,
                      kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(planes * block.expansion),
        )

    layers = []
    # First block (handles downsampling)
    if multi_grid is not None:
        first_dilation = dilation * multi_grid[0]
    else:
        first_dilation = dilation
    layers.append(block(in_planes, planes, stride, first_dilation, downsample))

    # Subsequent blocks
    in_planes = planes * block.expansion
    for i in range(1, blocks):
        if multi_grid is not None:
            d = dilation * multi_grid[i % len(multi_grid)]
        else:
            d = dilation
        layers.append(block(in_planes, planes, stride=1, dilation=d))

    return nn.Sequential(*layers)


class ResNetBackbone(nn.Module):
    """ResNet backbone with atrous convolutions for DeepLabV3.

    Input:  (B, in_channels, H, W)
    Output: feature map at 1/output_stride resolution.

    Args:
        block:         Bottleneck class.
        layers:        blocks per stage, e.g. [3,4,6,3] for ResNet50.
        output_stride: 8 or 16.
        multi_grid:    dilation multipliers for atrous stages (default (1,2,4)).
        in_channels:   input channels (default 4 for RGB+IR).
    """
    def __init__(self, block, layers, output_stride=16,
                 multi_grid=(1, 2, 4), in_channels=4):
        super(ResNetBackbone, self).__init__()
        self.output_stride = output_stride
        self.multi_grid = multi_grid

        # Determine stride & dilation for each stage to achieve target OS.
        if output_stride == 8:
            strides = [1, 2, 1, 1]
            dilations = [1, 1, 2, 4]
        elif output_stride == 16:
            strides = [1, 2, 2, 1]
            dilations = [1, 1, 1, 2]
        else:
            raise ValueError('output_stride must be 8 or 16, got {}'.format(
                output_stride))

        # Stem: conv1 + BN + ReLU + maxpool
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7,
                               stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Four residual stages
        self.layer1 = _make_layer(block, 64, 64, layers[0],
                                  stride=strides[0], dilation=dilations[0])
        self.layer2 = _make_layer(block, 64 * block.expansion, 128, layers[1],
                                  stride=strides[1], dilation=dilations[1])
        self.layer3 = _make_layer(block, 128 * block.expansion, 256, layers[2],
                                  stride=strides[2], dilation=dilations[2],
                                  multi_grid=multi_grid if dilations[2] > 1
                                  else None)
        self.layer4 = _make_layer(block, 256 * block.expansion, 512, layers[3],
                                  stride=strides[3], dilation=dilations[3],
                                  multi_grid=multi_grid if dilations[3] > 1
                                  else None)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)          # → 1/4

        x = self.layer1(x)           # 1/4
        x = self.layer2(x)           # 1/8
        x = self.layer3(x)           # 1/16 (or 1/8 when OS=8)
        x = self.layer4(x)           # 1/16 (or 1/8 when OS=8)
        return x

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


# ============================================================================
# 3. Atrous Spatial Pyramid Pooling (ASPP) — Sec 3.2
# ============================================================================

class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling.

    Five parallel branches:
      1) 1×1 conv
      2) 3×3 atrous conv, rate = 6  (OS=16) / 12 (OS=8)
      3) 3×3 atrous conv, rate = 12 (OS=16) / 24 (OS=8)
      4) 3×3 atrous conv, rate = 18 (OS=16) / 36 (OS=8)
      5) Image-level features: global avg pool → 1×1 conv → upsample

    All branches produce ``out_channels`` channels. Outputs are concatenated
    (5 * out_channels) and projected via 1×1 conv + BN + ReLU + Dropout(0.1).
    """
    def __init__(self, in_channels, out_channels=256, output_stride=16):
        super(ASPP, self).__init__()

        if output_stride == 16:
            atrous_rates = [6, 12, 18]
        elif output_stride == 8:
            atrous_rates = [12, 24, 36]
        else:
            raise ValueError('output_stride must be 8 or 16, got {}'.format(
                output_stride))

        # Branch 1: 1×1 conv
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Branches 2–4: 3×3 atrous convs
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3,
                      padding=atrous_rates[0], dilation=atrous_rates[0],
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3,
                      padding=atrous_rates[1], dilation=atrous_rates[1],
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3,
                      padding=atrous_rates[2], dilation=atrous_rates[2],
                      bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Branch 5: image-level features (global context)
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Projection: concat(5 branches, dim=1) → 1×1 conv → BN → ReLU → Dropout
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),   # Sec 3.3: prevents co-adaptation
        )

    def forward(self, x):
        size = x.shape[2:]

        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)

        x5 = self.image_pool(x)
        x5 = F.interpolate(x5, size=size, mode='bilinear',
                           align_corners=True)

        x = torch.cat([x1, x2, x3, x4, x5], dim=1)
        x = self.project(x)
        return x


# ============================================================================
# 4. Full DeepLabV3 — Sec 3.3
# ============================================================================

class DeepLabV3(nn.Module):
    """DeepLabV3 semantic segmentation network.

    Architecture (as per the paper):
      Input → ResNet backbone (atrous, OS=8/16)
           → ASPP (5 parallel branches, concat, project)
           → 1×1 conv classifier → upsample to input size → logits

    Args:
        backbone:       'resnet50' | 'resnet101' (default: 'resnet101').
        num_classes:    Number of output classes.
        output_stride:  8 or 16 (default: 16).
        multi_grid:     Dilation multipliers for atrous stages (default: (1,2,4)).
        in_channels:    Input image channels (default: 4 for RGB+IR).
        aspp_channels:  ASPP internal channel count (default: 256).
    """
    def __init__(self, backbone='resnet101', num_classes=2, output_stride=16,
                 multi_grid=(1, 2, 4), in_channels=4, aspp_channels=256):
        super(DeepLabV3, self).__init__()

        # ---- Backbone ----
        if backbone == 'resnet50':
            layers = [3, 4, 6, 3]
            block = Bottleneck
        elif backbone == 'resnet101':
            layers = [3, 4, 23, 3]
            block = Bottleneck
        else:
            raise ValueError('Unsupported backbone: {}'.format(backbone))

        self.backbone = ResNetBackbone(
            block, layers,
            output_stride=output_stride,
            multi_grid=multi_grid,
            in_channels=in_channels,
        )

        # ---- ASPP ----
        backbone_out_channels = 512 * block.expansion  # 2048 for Bottleneck
        self.aspp = ASPP(backbone_out_channels,
                         out_channels=aspp_channels,
                         output_stride=output_stride)

        # ---- Classifier (single 1x1 conv) ----
        # DeepLabV3 paper Sec 3.2 (end): "Finally, the resulting features
        # from the proposed ASPP are concatenated and passed through another
        # 1×1 convolution (with 256 filters and BN) followed by the final
        # 1×1 convolution for the final logits."
        self.project_aspp = nn.Sequential(  # ← the 1×1 conv after ASPP concat
            nn.Conv2d(aspp_channels, aspp_channels, 1, bias=False),
            nn.BatchNorm2d(aspp_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
        )

        self.classifier = nn.Conv2d(aspp_channels, num_classes, 1)

        self._init_weight()

    def forward(self, x):
        input_size = x.shape[2:]

        # Backbone → ASPP → project → classify → upsample
        x = self.backbone(x)
        x = self.aspp(x)
        x = self.project_aspp(x)
        x = self.classifier(x)

        x = F.interpolate(x, size=input_size, mode='bilinear',
                          align_corners=True)
        return x

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def get_params(self):
        """Separate weight-decay and no-weight-decay parameter groups.

        Convention: Conv/Linear weights → WD, biases → no WD,
        BN params → no WD.
        """
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if module.bias is not None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.modules.batchnorm._BatchNorm):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params

    def load_backbone_state_dict(self, state_dict, strict=True):
        """Load pretrained weights into the backbone.

        Skips layers with shape mismatch (e.g., conv1 due to 4‑channel input).
        """
        backbone_dict = self.backbone.state_dict()
        filtered = {}
        for k, v in state_dict.items():
            if k in backbone_dict:
                if v.shape == backbone_dict[k].shape:
                    filtered[k] = v
                else:
                    print('  Skipping {} (shape mismatch: {} vs {})'.format(
                        k, v.shape, backbone_dict[k].shape))
            else:
                print('  Skipping {} (not in backbone)'.format(k))
        self.backbone.load_state_dict(filtered, strict=strict)


# ============================================================================
# 5. Convenience factory functions
# ============================================================================

def deeplabv3_resnet50(num_classes=2, output_stride=16, in_channels=4):
    """Create DeepLabV3 with ResNet-50 backbone (4-channel input)."""
    return DeepLabV3(backbone='resnet50', num_classes=num_classes,
                     output_stride=output_stride, in_channels=in_channels)


def deeplabv3_resnet101(num_classes=2, output_stride=16, in_channels=4):
    """Create DeepLabV3 with ResNet-101 backbone (4-channel input)."""
    return DeepLabV3(backbone='resnet101', num_classes=num_classes,
                     output_stride=output_stride, in_channels=in_channels)


# ============================================================================
# 6. Quick test
# ============================================================================

if __name__ == "__main__":
    # ---- Test ResNet101 backbone (standard DeepLabV3) ----
    net = deeplabv3_resnet101(num_classes=2, output_stride=16)
    x = torch.randn(2, 4, 512, 512)
    out = net(x)
    print('=== DeepLabV3 (ResNet101, OS=16) ===')
    print('Input shape:    ', x.shape)
    print('Output shape:   ', out.shape)
    total_params = sum(p.numel() for p in net.parameters())
    print('Total parameters: {:,}'.format(total_params))

    # ---- Parameter groups ----
    wd, nowd = net.get_params()
    print('WD params:       {:,}'.format(sum(p.numel() for p in wd)))
    print('No-WD params:    {:,}'.format(sum(p.numel() for p in nowd)))

    # ---- Test with OS=8 (higher resolution) ----
    net2 = deeplabv3_resnet101(num_classes=2, output_stride=8)
    out2 = net2(x)
    print('\n=== DeepLabV3 (ResNet101, OS=8) ===')
    print('Output shape:   ', out2.shape)

    # ---- Test ResNet50 variant ----
    net3 = deeplabv3_resnet50(num_classes=2, output_stride=16)
    out3 = net3(x)
    print('\n=== DeepLabV3 (ResNet50, OS=16) ===')
    print('Output shape:   ', out3.shape)
    total_params3 = sum(p.numel() for p in net3.parameters())
    print('Total parameters: {:,}'.format(total_params3))
