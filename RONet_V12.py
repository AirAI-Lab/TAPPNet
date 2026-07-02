
"""
RONet V12 (Refined) - DroneVehicle-oriented Refinement

Changes from V11:
  1. Dual lightweight modal branches + 4-ch main backbone + residual gating
  2. GSE_V2 (simplified): RHF harmonic response + DASG direction-adaptive gating
  3. [NEW] ViewAngleEncoder: relative position bias + scale-aware features
     to handle view-angle variation in drone-captured imagery
  4. EnhancedModalGate: channel + spatial dual attention
  5. AttDecoderBlock: attention-weighted skip fusion decoder
  6. [NEW] AdaptiveRefinementHead: unified small-target amplification +
     boundary-aware refinement + deep-supervision auxiliary output
     (replaces separate SmallTargetFeatureProtector + PredictionRefinementHead)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ========================== Building Blocks ==========================
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, ks=3, stride=1, padding=1, dilation=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, stride, padding,
                               dilation=dilation, groups=groups, bias=False)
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


def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
    layers = [block(in_ch, out_ch, stride, dilation)]
    for _ in range(1, num_blocks):
        layers.append(block(out_ch * block.expansion, out_ch, 1, dilation))
    return nn.Sequential(*layers)


# ========================== GSE V2 (Simplified) ==========================
class GSE_V2(nn.Module):
    """
    Generalized Shape Encoder V2 (Simplified)

    Two branches instead of three:
      RHF (Harmonic Response Head): 3-layer depthwise cascade
        captures low/mid/high-frequency shape patterns.
      DASG (Direction-Adaptive Shape Gating): H/V/D1/D2 directional
        convolutions with channel attention weighting.
    Geometric Mixer: 1x1 concat-mix + residual.

    Removed GME (deformable offset) - now handled by ViewAngleEncoder.
    """
    def __init__(self, channels, k=3):
        super().__init__()
        c = channels
        pad = k // 2

        # RHF: 3-layer depthwise cascade
        self.rhf = nn.Sequential(
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True),
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True),
            nn.Conv2d(c, c, k, padding=pad, groups=c, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True),
        )

        # DASG: 4 directional convolutions + channel attention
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
            nn.Sigmoid(),
        )

        # Geometric Mixer: 2 branches -> 1x1 mix
        self.geo_mix = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        rhf_feat = self.rhf(x)

        h_feat = self.dash_h(x)
        v_feat = self.dash_v(x)
        d1_feat = self.dash_d1(x)
        d2_feat = self.dash_d2(x)
        stacked = torch.stack([h_feat, v_feat, d1_feat, d2_feat], dim=0)
        attn = self.dash_attn(x)
        dash_feat = (stacked * attn.view(4, -1, 1, 1, 1)).sum(dim=0)

        mix = self.geo_mix(torch.cat([rhf_feat, dash_feat], dim=1))
        out = x + mix
        return self.relu(torch.clamp(out, -20, 20))


# ========================== View Angle Encoder ==========================
class ViewAngleEncoder(nn.Module):
    """
    View-Angle Encoder (VAE)

    Addresses view-angle bias in drone imagery where vehicles appear
    at different orientations and scales depending on drone altitude/angle.

    Components:
      1. Relative Position Bias: learnable 2D positional embedding
         that encodes spatial relationships view-angle-dependent.
      2. Scale-Aware Channel Reweighting: global avg+max stats -> MLP -> weights.
         Handles same-class vehicles at different sizes under different angles.
      3. Orientation-Aware Convolution: depthwise conv with 4 rotation-sensitive
         kernels + learned mixing weights for orientation distribution shifts.
    """
    def __init__(self, channels):
        super().__init__()
        c = channels
        # Relative position bias: learnable 2D embedding
        self.pos_embed_x = nn.Parameter(torch.randn(1, c, 1, 1) * 0.02)
        self.pos_embed_y = nn.Parameter(torch.randn(1, c, 1, 1) * 0.02)

        # Scale-aware reweighting
        self.scale_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c * 2, max(c // 4, 16), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 16), c, 1),
            nn.Sigmoid(),
        )

        # Orientation-aware: 4 directional depthwise convolutions
        self.ori_kernels = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
                nn.BatchNorm2d(c),
            )
            for _ in range(4)
        ])
        self.ori_mix = nn.Sequential(
            nn.Conv2d(c * 4, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. Relative position bias
        pos_x = self.pos_embed_x.expand(-1, -1, 1, W) * torch.linspace(
            -1, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W)
        pos_y = self.pos_embed_y.expand(-1, -1, H, -1) * torch.linspace(
            -1, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1)
        x = x + pos_x + pos_y

        # 2. Scale-aware channel reweighting
        scale_stats = torch.cat([
            x.mean(dim=(2, 3), keepdim=True),
            x.amax(dim=(2, 3), keepdim=True),
        ], dim=1)
        scale_w = self.scale_gate(scale_stats)
        x = x * scale_w

        # 3. Orientation-aware mixing
        ori_feats = [k(x) for k in self.ori_kernels]
        ori_weights = self.ori_mix(torch.cat(ori_feats, dim=1))
        ori_out = sum(f * ori_weights for f in ori_feats)

        out = x + ori_out
        return self.relu(torch.clamp(out, -20, 20))


# ========================== Decoder ==========================
class AttDecoderBlock(nn.Module):
    """
    Attention-Gated Skip Decoder.
    Channel attention controls how much skip feature to fuse.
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
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            ConvBNReLU(out_ch * 2, out_ch, 3, padding=1),
            ConvBNReLU(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:],
                             mode='bilinear', align_corners=False)
        skip_w = self.conv_skip(skip)
        attn = self.skip_attn(torch.cat([x_up, skip_w], dim=1))
        skip_w = skip_w * attn
        return self.refine(torch.cat([x_up, skip_w], dim=1))


# ========================== Modal Gate ==========================
class EnhancedModalGate(nn.Module):
    """
    Channel + Spatial Dual Attention Gate for RGB/IR fusion.
    """
    def __init__(self, channels):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, max(channels // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // 4, 8), 2, 1),
            nn.Sigmoid(),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, rgb_feat, ir_feat):
        combined = torch.cat([rgb_feat, ir_feat], dim=1)
        w = self.channel_attn(combined)
        wr, wi = w[:, 0:1], w[:, 1:2]
        rgb_gated = rgb_feat * wr
        ir_gated = ir_feat * wi

        diff = torch.abs(rgb_feat - ir_feat)
        summ = rgb_feat + ir_feat
        spatial_map = torch.cat([
            diff.mean(dim=1, keepdim=True),
            summ.mean(dim=1, keepdim=True),
        ], dim=1)
        spatial_mask = self.spatial_attn(spatial_map)

        return (rgb_gated + ir_gated) * spatial_mask


# ========================== Adaptive Refinement Head ==========================
class AdaptiveRefinementHead(nn.Module):
    """
    Unified refinement module replacing separate SmallTargetFeatureProtector
    and PredictionRefinementHead.

    Three sub-components in one module:
      1. Small-Target Amplification: dual-scale detection (dilation 1,2)
         -> spatial attention mask that boosts small-object activations.
      2. Boundary-Aware Refinement: coarse prediction gradient analysis
         -> boundary mask -> selective feature refinement at uncertain regions.
      3. Deep-Supervision Auxiliary Output: side output from high-resolution
         features for additional gradient signal during training.

    Design rationale:
      - Merging reduces overlapping spatial attention masks (was 3, now 1 unified)
      - Shared feature pathway avoids redundant convolutions
      - Single auxiliary output instead of separate detection heads
    """
    def __init__(self, in_ch, num_classes):
        super().__init__()
        c = in_ch

        # --- Small-target detection (2 scales instead of 3) ---
        self.det_d1 = ConvBNReLU(c, c // 4, 3, padding=1)
        self.det_d2 = ConvBNReLU(c, c // 4, 3, padding=2, dilation=2)
        self.det_merge = nn.Sequential(
            nn.Conv2d(c // 4 * 2, 1, 1, bias=False),
            nn.BatchNorm2d(1),
        )
        self.temperature = nn.Parameter(torch.tensor(1.0))

        # --- Shared amplification + refinement backbone ---
        self.shared_refine = nn.Sequential(
            ConvBNReLU(c, c, 3, padding=1),
            ConvBNReLU(c, c, 3, padding=1),
        )

        # --- Boundary detection from coarse logits ---
        self.boundary_det = nn.Sequential(
            nn.Conv2d(num_classes, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU6(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),
        )

        # --- Output heads ---
        self.main_head = nn.Sequential(
            ConvBNReLU(c, 32, 3, padding=1),
            nn.Conv2d(32, num_classes, 1),
        )
        self.aux_head = nn.Sequential(
            ConvBNReLU(c, max(c // 2, 16), 3, padding=1),
            nn.Conv2d(max(c // 2, 16), num_classes, 1),
        )

        self.relu = nn.ReLU6(inplace=True)

    def forward(self, feat, coarse_logits, return_aux=False):
        """
        Args:
            feat: high-res feature [B, C, H, W] (from c2)
            coarse_logits: decoder output [B, num_classes, H', W']
            return_aux: whether to return auxiliary output (training only)
        Returns:
            refined_logits: [B, num_classes, H, W]
            aux_logits: [B, num_classes, H, W] if return_aux
        """
        # 1. Small-target detection -> spatial attention mask
        d1 = self.det_d1(feat)
        d2 = self.det_d2(feat)
        det_map = self.det_merge(torch.cat([d1, d2], dim=1))
        det_mask = F.softplus(det_map, beta=self.temperature.item())
        det_mask = det_mask / (det_mask.amax(dim=(2, 3), keepdim=True) + 1e-8)

        # 2. Amplify small-target regions + boundary-aware refinement
        refined = self.shared_refine(feat) * det_mask
        refined = refined + feat  # residual

        # 3. Boundary mask from coarse prediction (upsampled to feat size)
        if coarse_logits.shape[2:] != feat.shape[2:]:
            coarse_up = F.interpolate(coarse_logits, size=feat.shape[2:],
                                      mode='bilinear', align_corners=False)
        else:
            coarse_up = coarse_logits
        boundary_mask = self.boundary_det(coarse_up)
        refined = refined * (1 + boundary_mask)  # boundary boost

        # 4. Output
        out = self.main_head(refined)

        if return_aux:
            aux = self.aux_head(refined)
            return out, aux
        return out


# ========================== Backbones ==========================
class Main4ChBackbone(nn.Module):
    """4-channel (RGB+IR) main backbone."""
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
    """Lightweight branch for single-modality (RGB or IR)."""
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


# ========================== RONet V12 (Refined) ==========================
class RONet_V12(nn.Module):
    """
    Refined RONet V12 for DroneVehicle segmentation.

    Architecture:
      Input [B, 4, H, W] (RGB + IR)
        |
        v
      Main4ChBackbone -> c2, c3, c4, c5
        |
        +-- LightModalBranch (RGB) -> c2r, c3r
        +-- LightModalBranch (IR)  -> c2i, c3i
        +-- EnhancedModalGate -> fused_c2, fused_c3
        |
        v
      ViewAngleEncoder (on c2, c3) -- handles drone angle/scale variation
        |
        v
      GSE_V2 (on all levels) -- shape-aware enhancement
        |
        v
      AttDecoderBlock x3 -- skip-connection fusion (replaces CrossScaleAttention)
        |
        v
      AdaptiveRefinementHead -- small-target + boundary + deep supervision
        |
        v
      Output [B, num_classes, H, W]
    """
    def __init__(
        self,
        num_classes=6,
        use_modal_branches: bool = True,
        use_gse: bool = True,
        use_view_angle: bool = True,
        use_att_decoder: bool = True,
        use_refinement: bool = True,
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()

        # --- Modal branches ---
        self.use_modal_branches = use_modal_branches
        if self.use_modal_branches:
            self.rgb_branch = LightModalBranch(in_channels=3)
            self.ir_branch = LightModalBranch(in_channels=1)
            self.gate_c2 = EnhancedModalGate(64)
            self.gate_c3 = EnhancedModalGate(128)

        # --- View angle encoder (NEW) ---
        self.use_view_angle = use_view_angle
        if self.use_view_angle:
            self.vae_c2 = ViewAngleEncoder(64)
            self.vae_c3 = ViewAngleEncoder(128)

        # --- GSE ---
        self.use_gse = use_gse
        if self.use_gse:
            self.gse_c2 = GSE_V2(64)
            self.gse_c3 = GSE_V2(128)
            self.gse_c4 = GSE_V2(256)
            self.gse_c5 = GSE_V2(512)

        # --- Decoder ---
        self.use_att_decoder = use_att_decoder
        self.dec_c5 = AttDecoderBlock(512, 256, 256)
        self.dec_c4 = AttDecoderBlock(256, 128, 128)
        self.dec_c3 = AttDecoderBlock(128, 64, 64)

        self.bu_refine = nn.Sequential(
            ConvBNReLU(64, 64, 3, padding=1),
            nn.Conv2d(64, 64, 3, padding=1),
        )
        self.coarse_head = nn.Sequential(
            ConvBNReLU(64, 32, 3, padding=1),
            nn.Conv2d(32, num_classes, 1),
        )

        # --- Adaptive refinement (NEW: merged small-target + boundary) ---
        self.use_refinement = use_refinement
        if self.use_refinement:
            self.refine_head = AdaptiveRefinementHead(64, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, fused, training=False):
        rgb = fused[:, 0:3, :, :]
        ir = fused[:, 3:4, :, :]
        input_size = fused.shape[2:]  # (H, W) of the original input

        c2, c3, c4, c5 = self.main_backbone(fused)

        if self.use_modal_branches:
            c2_r, c3_r = self.rgb_branch(rgb)
            c2_i, c3_i = self.ir_branch(ir)
            c2 = c2 + self.gate_c2(c2_r, c2_i)
            c3 = c3 + self.gate_c3(c3_r, c3_i)

        # View angle encoding: handle drone angle/scale variation
        if self.use_view_angle:
            c2 = self.vae_c2(c2)
            c3 = self.vae_c3(c3)

        # Shape-aware enhancement
        if self.use_gse:
            c2 = self.gse_c2(c2)
            c3 = self.gse_c3(c3)
            c4 = self.gse_c4(c4)
            c5 = self.gse_c5(c5)

        # Decoder (skip connections handle cross-scale interaction)
        d5 = self.dec_c5(c5, c4)
        d4 = self.dec_c4(d5, c3)
        d3 = self.dec_c3(d4, c2)
        d3 = self.bu_refine(d3)
        coarse_logits = self.coarse_head(d3)

        # Unified refinement: small-target + boundary
        if self.use_refinement:
            if training:
                out, aux_logits = self.refine_head(c2, coarse_logits, return_aux=True)
                out = F.interpolate(out, size=input_size,
                                    mode='bilinear', align_corners=False)
                aux_out = F.interpolate(aux_logits, size=input_size,
                                        mode='bilinear', align_corners=False)
                return out, aux_out
            else:
                out = self.refine_head(c2, coarse_logits, return_aux=False)
                out = F.interpolate(out, size=input_size,
                                    mode='bilinear', align_corners=False)
                return out
        else:
            return F.interpolate(coarse_logits, scale_factor=4,
                                 mode='bilinear', align_corners=False)


# ========================== Test ==========================
if __name__ == "__main__":
    model = RONet_V12(num_classes=2)
    fused_input = torch.randn(2, 4, 512, 512)

    model.eval()
    with torch.no_grad():
        output = model(fused_input, training=False)
    print(f"[Inference] output shape: {output.shape}")

    model.train()
    out, aux_out = model(fused_input, training=True)
    print(f"[Training] main shape: {out.shape}, aux shape: {aux_out.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params / 1e6:.2f}M")
