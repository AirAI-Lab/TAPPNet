#!/usr/bin/python
# -*- encoding: utf-8 -*-

"""
UNet++ (Nested U-Net) — rigorous one-to-one replication of:
  Zhou et al., "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"
  DLMIA / MICCAI 2018.

Architecture summary (5 levels, 4 nested skip depths):
  ┌─────────────────────────────────────────────────────┐
  │ X0_0 ── X0_1 ── X0_2 ── X0_3 ── X0_4 ──► output   │
  │  │       │       │       │                         │
  │ X1_0 ── X1_1 ── X1_2 ── X1_3                       │
  │  │       │       │                                  │
  │ X2_0 ── X2_1 ── X2_2                                │
  │  │       │                                           │
  │ X3_0 ── X3_1                                         │
  │  │                                                    │
  │ X4_0 (bottleneck)                                    │
  └─────────────────────────────────────────────────────┘
Each node X{i,j} = VGGBlock(cat[ X{i,0..j-1}, up(X{i+1,j-1}) ]).
Deep supervision: outputs from X0_1 .. X0_4 can be collected.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VGGBlock(nn.Module):
    """Two consecutive (Conv3x3 -> BN -> ReLU) blocks — the basic
    convolution unit used throughout UNet++ for every node."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class NestedUNet(nn.Module):
    """UNet++ with nested / dense skip pathways.

    Parameters
    ----------
    in_ch : int
        Number of input channels (4 for RGB+IR fusion).
    out_ch : int
        Number of output classes (2 for binary segmentation).
    nb_filter : tuple or list of 5 ints, optional
        Base filter counts for the 5 encoder levels.
        Default: [64, 128, 256, 512, 512].
    deep_supervision : bool
        If True, return a list [out1, out2, out3, out4] from X0_1 …
        X0_4 respectively.  If False (default), return only out4.
    """

    def __init__(self, in_ch=4, out_ch=6,
                 nb_filter=None, deep_supervision=False):
        super().__init__()
        self.deep_supervision = deep_supervision

        if nb_filter is None:
            nb_filter = [64, 128, 256, 512, 512]

        # ------------------------------------------------------------------
        # 1.  Encoder nodes  (j = 0, left-most column)
        # ------------------------------------------------------------------
        self.pool = nn.MaxPool2d(2, 2)

        self.conv0_0 = VGGBlock(in_ch, nb_filter[0])
        self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1])
        self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2])
        self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3])
        self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4])

        # ------------------------------------------------------------------
        # 2.  Nested skip pathway  (j = 1)
        #     input: cat(X{i,0},  up(X{i+1,0}))
        # ------------------------------------------------------------------
        self.conv0_1 = VGGBlock(nb_filter[0] + nb_filter[1], nb_filter[0])
        self.conv1_1 = VGGBlock(nb_filter[1] + nb_filter[2], nb_filter[1])
        self.conv2_1 = VGGBlock(nb_filter[2] + nb_filter[3], nb_filter[2])
        self.conv3_1 = VGGBlock(nb_filter[3] + nb_filter[4], nb_filter[3])

        # ------------------------------------------------------------------
        # 3.  Nested skip pathway  (j = 2)
        #     input: cat(X{i,0}, X{i,1},  up(X{i+1,1}))
        # ------------------------------------------------------------------
        self.conv0_2 = VGGBlock(nb_filter[0] * 2 + nb_filter[1], nb_filter[0])
        self.conv1_2 = VGGBlock(nb_filter[1] * 2 + nb_filter[2], nb_filter[1])
        self.conv2_2 = VGGBlock(nb_filter[2] * 2 + nb_filter[3], nb_filter[2])

        # ------------------------------------------------------------------
        # 4.  Nested skip pathway  (j = 3)
        #     input: cat(X{i,0}, X{i,1}, X{i,2},  up(X{i+1,2}))
        # ------------------------------------------------------------------
        self.conv0_3 = VGGBlock(nb_filter[0] * 3 + nb_filter[1], nb_filter[0])
        self.conv1_3 = VGGBlock(nb_filter[1] * 3 + nb_filter[2], nb_filter[1])

        # ------------------------------------------------------------------
        # 5.  Deepest nested skip  (j = 4, only at level 0)
        #     input: cat(X0_0, X0_1, X0_2, X0_3,  up(X1_3))
        # ------------------------------------------------------------------
        self.conv0_4 = VGGBlock(nb_filter[0] * 4 + nb_filter[1], nb_filter[0])

        # ------------------------------------------------------------------
        # 6.  Output 1x1 convolutions (one per deep-supervision head)
        # ------------------------------------------------------------------
        self.out1 = nn.Conv2d(nb_filter[0], out_ch, 1)
        self.out2 = nn.Conv2d(nb_filter[0], out_ch, 1)
        self.out3 = nn.Conv2d(nb_filter[0], out_ch, 1)
        self.out4 = nn.Conv2d(nb_filter[0], out_ch, 1)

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

    def forward(self, x):
        # ==============================================================
        # Encoder pathway
        # ==============================================================
        x0_0 = self.conv0_0(x)                    #  H x W

        x1_0 = self.conv1_0(self.pool(x0_0))      #  H/2 x W/2

        x2_0 = self.conv2_0(self.pool(x1_0))      #  H/4 x W/4

        x3_0 = self.conv3_0(self.pool(x2_0))      #  H/8 x W/8

        x4_0 = self.conv4_0(self.pool(x3_0))      #  H/16 x W/16

        # ==============================================================
        # Nested skip pathway — j = 1
        # ==============================================================
        x0_1 = self.conv0_1(torch.cat([
            x0_0,
            F.interpolate(x1_0, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        x1_1 = self.conv1_1(torch.cat([
            x1_0,
            F.interpolate(x2_0, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        x2_1 = self.conv2_1(torch.cat([
            x2_0,
            F.interpolate(x3_0, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        x3_1 = self.conv3_1(torch.cat([
            x3_0,
            F.interpolate(x4_0, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        # ==============================================================
        # Nested skip pathway — j = 2
        # ==============================================================
        x0_2 = self.conv0_2(torch.cat([
            x0_0, x0_1,
            F.interpolate(x1_1, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        x1_2 = self.conv1_2(torch.cat([
            x1_0, x1_1,
            F.interpolate(x2_1, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        x2_2 = self.conv2_2(torch.cat([
            x2_0, x2_1,
            F.interpolate(x3_1, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        # ==============================================================
        # Nested skip pathway — j = 3
        # ==============================================================
        x0_3 = self.conv0_3(torch.cat([
            x0_0, x0_1, x0_2,
            F.interpolate(x1_2, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        x1_3 = self.conv1_3(torch.cat([
            x1_0, x1_1, x1_2,
            F.interpolate(x2_2, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        # ==============================================================
        # Nested skip pathway — j = 4
        # ==============================================================
        x0_4 = self.conv0_4(torch.cat([
            x0_0, x0_1, x0_2, x0_3,
            F.interpolate(x1_3, scale_factor=2,
                          mode='bilinear', align_corners=False),
        ], dim=1))

        # ==============================================================
        # Outputs
        # ==============================================================
        if self.deep_supervision:
            out1 = self.out1(x0_1)
            out2 = self.out2(x0_2)
            out3 = self.out3(x0_3)
            out4 = self.out4(x0_4)
            # Each head operates at its native resolution; the loss
            # function should resize logits to match the label.
            return [out1, out2, out3, out4]

        # Default: use only the deepest nested output (X0_4).
        return self.out4(x0_4)


# ============================================================================
# 7. Quick test
# ============================================================================

if __name__ == "__main__":
    # ---- Default single-output mode (out_ch=6 for DroneVehicle) ----
    net = NestedUNet(in_ch=4, out_ch=6, deep_supervision=False)
    x = torch.randn(2, 4, 256, 256)
    out = net(x)
    print('=== NestedUNet (single output) ===')
    print('Input shape:    ', x.shape)
    print('Output shape:   ', out.shape)
    total_params = sum(p.numel() for p in net.parameters())
    print('Total parameters: {:,}'.format(total_params))

    # ---- Parameter groups ----
    wd, nowd = net.get_params()
    print('WD params:       {:,}'.format(sum(p.numel() for p in wd)))
    print('No-WD params:    {:,}'.format(sum(p.numel() for p in nowd)))

    # ---- Deep supervision mode ----
    net_ds = NestedUNet(in_ch=4, out_ch=6, deep_supervision=True)
    outs = net_ds(x)
    print('\n=== NestedUNet (deep supervision, 4 heads) ===')
    for i, o in enumerate(outs):
        print('  Head X0_{}:   {}'.format(i + 1, o.shape))
    total_params_ds = sum(p.numel() for p in net_ds.parameters())
    print('Total parameters: {:,}'.format(total_params_ds))

    # ---- Binary segmentation variant (out_ch=2) ----
    net2 = NestedUNet(in_ch=4, out_ch=2, deep_supervision=False)
    out2 = net2(x)
    print('\n=== NestedUNet (binary, 2-class) ===')
    print('Output shape:   ', out2.shape)
    total_params2 = sum(p.numel() for p in net2.parameters())
    print('Total parameters: {:,}'.format(total_params2))
