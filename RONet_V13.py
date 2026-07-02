"""
RONet V13 (Adaptive Modality-Aware) - DroneVehicle Day/Night Adaptive Fusion

Design Philosophy (Motivation):
  The DroneVehicle dataset contains both day and night imagery. At night,
  infrared (thermal) channels carry strong vehicle signatures while visible
  light is degraded; during daytime, visible light provides richer texture
  and color cues. Additionally, environmental temperature affects how "hot"
  IR targets appear relative to their surroundings. Rather than applying
  a fixed fusion strategy, V13 introduces:

  1. ModalityQualityAssessor: evaluates the information density/strength
     of each modality (gradient energy + activation statistics) and outputs
     dominance weights (which modality is more informative) plus a
     complementarity score (how much both modalities contribute uniquely).

  2. AdaptiveModalFusion: routes features through three pathways:
     - Primary pathway: emphasizes the dominant modality
     - Complementary pathway: captures difference/unique information
     - Balanced pathway: equal-weight fusion as fallback
     Final output is quality-weighted combination.

  3. EnhancedModalBranch: deeper per-modality feature extractor with
     GSE blocks, replacing the lightweight LightModalBranch from V12.

  4. Quality-Aware Decoder: AttDecoderBlock receives quality scores to
     dynamically adjust skip-connection attention.

Changes from V12:
  1. EnhancedModalBranch (replaces LightModalBranch): deeper + GSE
  2. ModalityQualityAssessor: NEW - evaluates modality information strength
  3. AdaptiveModalFusion (replaces EnhancedModalGate): quality-aware routing
  4. QualityAwareAttDecoderBlock: quality-conditioned skip attention
  5. Main4ChBackbone, GSE_V2, ViewAngleEncoder, AdaptiveRefinementHead
     remain unchanged from V12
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


# ========================== GSE V2 (from V12, unchanged) ==========================
class GSE_V2(nn.Module):
    """
    Generalized Shape Encoder V2 (Simplified)
    RHF harmonic response + DASG direction-adaptive gating + Geometric Mixer.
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

        # Geometric Mixer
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


# ========================== View Angle Encoder (from V12, unchanged) ==========================
class ViewAngleEncoder(nn.Module):
    """
    View-Angle Encoder: relative position bias + scale-aware + orientation-aware.
    """
    def __init__(self, channels):
        super().__init__()
        c = channels
        self.pos_embed_x = nn.Parameter(torch.randn(1, c, 1, 1) * 0.02)
        self.pos_embed_y = nn.Parameter(torch.randn(1, c, 1, 1) * 0.02)

        self.scale_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c * 2, max(c // 4, 16), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 16), c, 1),
            nn.Sigmoid(),
        )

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
        pos_x = self.pos_embed_x.expand(-1, -1, 1, W) * torch.linspace(
            -1, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W)
        pos_y = self.pos_embed_y.expand(-1, -1, H, -1) * torch.linspace(
            -1, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1)
        x = x + pos_x + pos_y

        scale_stats = torch.cat([
            x.mean(dim=(2, 3), keepdim=True),
            x.amax(dim=(2, 3), keepdim=True),
        ], dim=1)
        scale_w = self.scale_gate(scale_stats)
        x = x * scale_w

        ori_feats = [k(x) for k in self.ori_kernels]
        ori_weights = self.ori_mix(torch.cat(ori_feats, dim=1))
        ori_out = sum(f * ori_weights for f in ori_feats)

        out = x + ori_out
        return self.relu(torch.clamp(out, -20, 20))


# ========================== Adaptive Refinement Head (from V12, unchanged) ==========================
class AdaptiveRefinementHead(nn.Module):
    """
    Unified refinement: small-target amplification + boundary-aware + deep supervision.
    """
    def __init__(self, in_ch, num_classes):
        super().__init__()
        c = in_ch

        self.det_d1 = ConvBNReLU(c, c // 4, 3, padding=1)
        self.det_d2 = ConvBNReLU(c, c // 4, 3, padding=2, dilation=2)
        self.det_merge = nn.Sequential(
            nn.Conv2d(c // 4 * 2, 1, 1, bias=False),
            nn.BatchNorm2d(1),
        )
        self.temperature = nn.Parameter(torch.tensor(1.0))

        self.shared_refine = nn.Sequential(
            ConvBNReLU(c, c, 3, padding=1),
            ConvBNReLU(c, c, 3, padding=1),
        )

        self.boundary_det = nn.Sequential(
            nn.Conv2d(num_classes, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU6(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),
        )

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
        d1 = self.det_d1(feat)
        d2 = self.det_d2(feat)
        det_map = self.det_merge(torch.cat([d1, d2], dim=1))
        det_mask = F.softplus(det_map, beta=self.temperature.item())
        det_mask = det_mask / (det_mask.amax(dim=(2, 3), keepdim=True) + 1e-8)

        refined = self.shared_refine(feat) * det_mask
        refined = refined + feat

        if coarse_logits.shape[2:] != feat.shape[2:]:
            coarse_up = F.interpolate(coarse_logits, size=feat.shape[2:],
                                      mode='bilinear', align_corners=False)
        else:
            coarse_up = coarse_logits
        boundary_mask = self.boundary_det(coarse_up)
        refined = refined * (1 + boundary_mask)

        out = self.main_head(refined)
        if return_aux:
            aux = self.aux_head(refined)
            return out, aux
        return out


# ========================== V13 Backbone (unchanged from V12) ==========================
class Main4ChBackbone(nn.Module):
    """4-channel (RGB+IR) main backbone. Identical to V12."""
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


# ========================== V13 NEW: Enhanced Modal Branch ==========================
class EnhancedModalBranch(nn.Module):
    """
    Enhanced single-modality feature extractor (replaces LightModalBranch).

    Deeper than V12's LightModalBranch:
      - stem (3 convs) -> maxpool -> layer1 (64ch) -> layer2 (128ch) -> layer3 (256ch)
      - GSE block at each scale for shape-aware extraction

    Outputs: c2 (64ch), c3 (128ch), c4 (256ch)
    This gives the quality assessor richer features to evaluate modality strength.
    """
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
        self.layer3 = _make_layer(BasicBlock, 128, 256, 2, 2)

        # GSE at each scale for shape-aware extraction
        self.gse_c2 = GSE_V2(64)
        self.gse_c3 = GSE_V2(128)
        self.gse_c4 = GSE_V2(256)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c2 = self.gse_c2(c2)
        c3 = self.layer2(c2)
        c3 = self.gse_c3(c3)
        c4 = self.layer3(c3)
        c4 = self.gse_c4(c4)
        return c2, c3, c4


# ========================== V13 NEW: Modality Quality Assessor ==========================
class ModalityQualityAssessor(nn.Module):
    """
    Evaluates the information density and usefulness of each modality.

    Motivation:
      - Night scenes: IR carries strong thermal signatures, visible is dark -> IR dominant
      - Day scenes: visible light has richer texture/color -> RGB dominant
      - Hot environments: IR background is noisy, visible might be clearer -> context dependent
      - Complementary: both modalities provide unique non-redundant information

    Architecture:
      1. Gradient Energy Module: local gradient magnitude per modality measures
         structural information density (sharper edges = more useful features).
      2. Activation Statistics Module: channel-wise mean+variance captures
         signal strength and diversity of features.
      3. Learnable Quality Scorer: MLP combines gradient energy + statistics
         into per-modality quality scores.
      4. Complementarity Estimator: measures how much each modality provides
         unique (non-overlapping) information.

    Outputs:
      alpha: RGB dominance weight [B, 1, 1, 1]  (higher = RGB more informative)
      beta:  IR dominance weight  [B, 1, 1, 1]  (higher = IR more informative)
      comp: complementarity score  [B, 1, 1, 1]  (higher = both contribute uniquely)
    """
    def __init__(self, channels):
        super().__init__()
        c = channels

        # Gradient energy extraction (depthwise, lightweight)
        self.grad_conv = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)

        # Activation statistics processing
        self.stat_proj = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
        )

        # Global quality scorer
        self.quality_mlp = nn.Sequential(
            nn.Linear(c * 2 + 2, max(c // 2, 16)),
            nn.ReLU(inplace=True),
            nn.Linear(max(c // 2, 16), 3),  # [rgb_score, ir_score, comp_score]
        )

    def forward(self, rgb_feat, ir_feat):
        # 1. Gradient energy: |conv(features)| as proxy for structural info density
        rgb_grad = self.grad_conv(rgb_feat).abs().mean(dim=1, keepdim=True)
        ir_grad = self.grad_conv(ir_feat).abs().mean(dim=1, keepdim=True)
        rgb_energy = F.adaptive_avg_pool2d(rgb_grad, 1)  # [B, 1, 1, 1]
        ir_energy = F.adaptive_avg_pool2d(ir_grad, 1)

        # 2. Activation statistics: mean + variance per modality
        rgb_mean = rgb_feat.mean(dim=(2, 3), keepdim=True)
        ir_mean = ir_feat.mean(dim=(2, 3), keepdim=True)
        rgb_var = rgb_feat.var(dim=(2, 3), keepdim=True)
        ir_var = ir_feat.var(dim=(2, 3), keepdim=True)

        rgb_stats = torch.cat([rgb_mean, rgb_var], dim=1)  # [B, 2C, 1, 1]
        ir_stats = torch.cat([ir_mean, ir_var], dim=1)
        rgb_stat_feat = self.stat_proj(rgb_stats).mean(dim=(2, 3))  # [B, C]
        ir_stat_feat = self.stat_proj(ir_stats).mean(dim=(2, 3))

        # 3. Combine gradient energy + statistics for quality scoring
        # Concatenate stat features [B, C*2] and energy scalars [B, 2]
        quality_signals = torch.cat([
            rgb_stat_feat, ir_stat_feat,           # [B, C*2]
            rgb_energy.flatten(1), ir_energy.flatten(1),  # [B, 2]
        ], dim=1)
        scores = self.quality_mlp(quality_signals)  # [B, 3]

        # 4. Normalize modality dominance via softmax
        modality_scores = scores[:, :2]  # [B, 2]
        dominance = F.softmax(modality_scores, dim=1)
        alpha = dominance[:, 0:1].unsqueeze(-1).unsqueeze(-1)  # RGB dominance [B, 1, 1, 1]
        beta = dominance[:, 1:2].unsqueeze(-1).unsqueeze(-1)   # IR dominance  [B, 1, 1, 1]

        # Complementarity score
        comp = torch.sigmoid(scores[:, 2:3]).unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]

        return alpha, beta, comp


# ========================== V13 NEW: Adaptive Modal Fusion ==========================
class AdaptiveModalFusion(nn.Module):
    """
    Quality-aware adaptive fusion of RGB and IR modal features.

    Replaces V12's EnhancedModalGate with a three-pathway adaptive router:

    Pathway 1 - Primary (dominant modality):
      Dominant modality features receive full weight, secondary gets residual.
      alpha_close_to_1 -> rgb_feat * alpha + ir_feat * (1-alpha)*0.2
      beta_close_to_1  -> ir_feat * beta  + rgb_feat * (1-beta)*0.2

    Pathway 2 - Complementary (unique information):
      |rgb - ir| captures what each modality uniquely provides
      (e.g., thermal signatures in IR, texture details in RGB)

    Pathway 3 - Balanced (equal fusion):
      (rgb + ir) / 2 as a stable fallback when both are equally informative

    Final output: weighted combination + residual connection.
    """
    def __init__(self, channels):
        super().__init__()
        c = channels

        # Primary pathway (emphasize dominant modality)
        self.primary_conv = nn.Sequential(
            ConvBNReLU(c, c, 3, padding=1),
            ConvBNReLU(c, c, 3, padding=1),
        )

        # Complementary pathway (capture unique info from each modality)
        self.comp_conv = nn.Sequential(
            ConvBNReLU(c * 2, c, 3, padding=1),
            ConvBNReLU(c, c, 3, padding=1),
        )

        # Balanced pathway (equal fusion refinement)
        self.balanced_conv = nn.Sequential(
            ConvBNReLU(c, c, 3, padding=1),
        )

        # Output mixing: pathway combination
        self.out_mix = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, rgb_feat, ir_feat, alpha, beta, comp_weight):
        """
        Args:
            rgb_feat: [B, C, H, W]
            ir_feat:  [B, C, H, W]
            alpha:    [B, 1, 1, 1] RGB dominance weight
            beta:     [B, 1, 1, 1] IR dominance weight
            comp_weight: [B, 1, 1, 1] complementarity score
        """
        # Pathway 1: Primary - emphasize the dominant modality
        primary_rgb = rgb_feat * alpha + ir_feat * (1 - alpha) * 0.2
        primary_ir = ir_feat * beta + rgb_feat * (1 - beta) * 0.2
        primary = self.primary_conv(primary_rgb + primary_ir)

        # Pathway 2: Complementary - capture unique non-overlapping info
        diff = torch.abs(rgb_feat - ir_feat)
        summ = (rgb_feat + ir_feat) * 0.5
        complementary = self.comp_conv(torch.cat([diff, summ], dim=1))

        # Pathway 3: Balanced - equal weight fallback
        balanced = self.balanced_conv((rgb_feat + ir_feat) * 0.5)

        # Quality-weighted combination
        out = torch.cat([
            primary * (alpha + beta),          # dominant modality weight
            complementary * comp_weight,       # complementarity weight
            balanced * (1 - comp_weight),      # balanced residual
        ], dim=1)
        out = self.out_mix(out)

        # Residual connection to preserve original features
        return self.relu(out + rgb_feat + ir_feat)


# ========================== V13 NEW: Quality-Aware AttDecoderBlock ==========================
class QualityAwareAttDecoderBlock(nn.Module):
    """
    Attention-Gated Skip Decoder with quality-conditioned skip weights.

    Enhancement over V12's AttDecoderBlock:
      - Receives modality quality scores (alpha, beta) to adjust how much
        skip features from each modality contribute to the fusion
      - When alpha (RGB dominant) is high, skip features originating from
        RGB-rich processing receive a boost
      - The quality scores modulate the channel attention dynamically
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)

        # Without quality: [x_up, skip_w] -> 2*out_ch channels
        self.skip_attn_base = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch * 2, max(out_ch // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(out_ch // 4, 8), out_ch, 1),
            nn.Sigmoid(),
        )
        # With quality: [x_up, skip_w, alpha, beta] -> 2*out_ch+2 channels
        self.skip_attn_quality = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch * 2 + 2, max(out_ch // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(out_ch // 4, 8), out_ch, 1),
            nn.Sigmoid(),
        )

        self.refine = nn.Sequential(
            ConvBNReLU(out_ch * 2, out_ch, 3, padding=1),
            ConvBNReLU(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, x, skip, alpha=None, beta=None):
        """
        Args:
            x:     decoder feature [B, in_ch, H, W]
            skip:  skip connection feature [B, skip_ch, H, W]
            alpha: RGB dominance [B, 1, 1, 1] (optional)
            beta:  IR dominance  [B, 1, 1, 1] (optional)
        """
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:],
                             mode='bilinear', align_corners=False)
        skip_w = self.conv_skip(skip)

        # Build attention input with optional quality conditioning
        if alpha is not None and beta is not None:
            # Expand quality scores to match spatial dims
            H, W = x_up.shape[2:]
            quality_map = torch.cat([alpha, beta], dim=1)  # [B, 2, 1, 1]
            quality_map = quality_map.expand(-1, -1, H, W)  # [B, 2, H, W]
            attn_input = torch.cat([x_up, skip_w, quality_map], dim=1)
            attn = self.skip_attn_quality(attn_input)
        else:
            attn_input = torch.cat([x_up, skip_w], dim=1)
            attn = self.skip_attn_base(attn_input)
        skip_w = skip_w * attn
        return self.refine(torch.cat([x_up, skip_w], dim=1))


# ========================== RONet V13 (Adaptive Modality-Aware) ==========================
class RONet_V13(nn.Module):
    """
    Adaptive Modality-Aware RONet V13 for DroneVehicle segmentation.

    Architecture Overview:

      Input [B, 4, H, W] (RGB + IR)
        |
        +-- Main4ChBackbone -> c2, c3, c4, c5
        |
        +-- EnhancedModalBranch(RGB) -> rgb_c2, rgb_c3, rgb_c4
        +-- EnhancedModalBranch(IR)  -> ir_c2,  ir_c3,  ir_c4
        |
        +-- ModalityQualityAssessor(rgb_c3, ir_c3) -> alpha, beta, comp
        |     (evaluates which modality is more informative)
        |
        +-- AdaptiveModalFusion(rgb_c2, ir_c2, alpha, beta, comp) -> fused_c2
        +-- AdaptiveModalFusion(rgb_c3, ir_c3, alpha, beta, comp) -> fused_c3
        |
        +-- c2 = c2 + fused_c2  (modality-enhanced)
        +-- c3 = c3 + fused_c3
        |
        +-- ViewAngleEncoder(c2, c3) -> handles drone angle/scale
        +-- GSE_V2(c2, c3, c4, c5)   -> shape-aware enhancement
        |
        +-- QualityAwareAttDecoder x3  -> quality-conditioned skip fusion
        |
        +-- AdaptiveRefinementHead     -> small-target + boundary + deep supervision
        |
        Output [B, num_classes, H, W]

    Key Innovation:
      The network dynamically adapts to day/night and environmental conditions
      by assessing modality information quality and routing features through
      the most appropriate pathway. This is critical for DroneVehicle where:
      - Night: IR features dominate (thermal vehicle signatures)
      - Day: RGB features dominate (texture/color details)
      - Mixed: complementary information from both modalities is fused
    """
    def __init__(
        self,
        num_classes=6,
        use_enhanced_branches: bool = True,
        use_quality_assessor: bool = True,
        use_adaptive_fusion: bool = True,
        use_gse: bool = True,
        use_view_angle: bool = True,
        use_quality_decoder: bool = True,
        use_refinement: bool = True,
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()

        # --- Enhanced Modal Branches (replaces V12's LightModalBranch) ---
        self.use_enhanced_branches = use_enhanced_branches
        if self.use_enhanced_branches:
            self.rgb_branch = EnhancedModalBranch(in_channels=3)
            self.ir_branch = EnhancedModalBranch(in_channels=1)

        # --- Modality Quality Assessor (NEW in V13) ---
        self.use_quality_assessor = use_quality_assessor
        if self.use_quality_assessor:
            # Assess quality at c3 scale (128ch) - rich enough for quality evaluation
            self.quality_assessor = ModalityQualityAssessor(128)

        # --- Adaptive Modal Fusion (replaces V12's EnhancedModalGate) ---
        self.use_adaptive_fusion = use_adaptive_fusion
        if self.use_adaptive_fusion:
            self.fusion_c2 = AdaptiveModalFusion(64)
            self.fusion_c3 = AdaptiveModalFusion(128)

        # --- View Angle Encoder (from V12) ---
        self.use_view_angle = use_view_angle
        if self.use_view_angle:
            self.vae_c2 = ViewAngleEncoder(64)
            self.vae_c3 = ViewAngleEncoder(128)

        # --- GSE (from V12) ---
        self.use_gse = use_gse
        if self.use_gse:
            self.gse_c2 = GSE_V2(64)
            self.gse_c3 = GSE_V2(128)
            self.gse_c4 = GSE_V2(256)
            self.gse_c5 = GSE_V2(512)

        # --- Quality-Aware Decoder (enhanced from V12) ---
        self.use_quality_decoder = use_quality_decoder
        self.dec_c5 = QualityAwareAttDecoderBlock(512, 256, 256)
        self.dec_c4 = QualityAwareAttDecoderBlock(256, 128, 128)
        self.dec_c3 = QualityAwareAttDecoderBlock(128, 64, 64)

        self.bu_refine = nn.Sequential(
            ConvBNReLU(64, 64, 3, padding=1),
            nn.Conv2d(64, 64, 3, padding=1),
        )
        self.coarse_head = nn.Sequential(
            ConvBNReLU(64, 32, 3, padding=1),
            nn.Conv2d(32, num_classes, 1),
        )

        # --- Adaptive Refinement (from V12) ---
        self.use_refinement = use_refinement
        if self.use_refinement:
            self.refine_head = AdaptiveRefinementHead(64, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, fused, training=False):
        """
        Args:
            fused:    [B, 4, H, W] (RGB 3ch + IR 1ch concatenated)
            training: bool, enables deep supervision auxiliary output
        Returns:
            If training: (main_out, aux_out, quality_info_dict)
            If not training: main_out
        """
        rgb = fused[:, 0:3, :, :]
        ir = fused[:, 3:4, :, :]
        input_size = fused.shape[2:]

        # --- Main backbone ---
        c2, c3, c4, c5 = self.main_backbone(fused)

        # --- Enhanced modal branches ---
        alpha, beta, comp = None, None, None
        if self.use_enhanced_branches:
            rgb_c2, rgb_c3, rgb_c4 = self.rgb_branch(rgb)
            ir_c2, ir_c3, ir_c4 = self.ir_branch(ir)

            # --- Modality quality assessment ---
            if self.use_quality_assessor:
                alpha, beta, comp = self.quality_assessor(rgb_c3, ir_c3)

            # --- Adaptive fusion ---
            if self.use_adaptive_fusion:
                if alpha is None:
                    # Fallback: no quality assessment, use equal fusion
                    alpha = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
                    beta = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
                    comp = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
                c2 = c2 + self.fusion_c2(rgb_c2, ir_c2, alpha, beta, comp)
                c3 = c3 + self.fusion_c3(rgb_c3, ir_c3, alpha, beta, comp)

        # --- View angle encoding ---
        if self.use_view_angle:
            c2 = self.vae_c2(c2)
            c3 = self.vae_c3(c3)

        # --- Shape-aware enhancement ---
        if self.use_gse:
            c2 = self.gse_c2(c2)
            c3 = self.gse_c3(c3)
            c4 = self.gse_c4(c4)
            c5 = self.gse_c5(c5)

        # --- Quality-aware decoder ---
        if self.use_quality_decoder and alpha is not None:
            d5 = self.dec_c5(c5, c4, alpha, beta)
            d4 = self.dec_c4(d5, c3, alpha, beta)
            d3 = self.dec_c3(d4, c2, alpha, beta)
        else:
            d5 = self.dec_c5(c5, c4)
            d4 = self.dec_c4(d5, c3)
            d3 = self.dec_c3(d4, c2)

        d3 = self.bu_refine(d3)
        coarse_logits = self.coarse_head(d3)

        # --- Adaptive refinement ---
        quality_info = {
            'alpha': alpha.detach() if alpha is not None else None,
            'beta': beta.detach() if beta is not None else None,
            'comp': comp.detach() if comp is not None else None,
        } if training else None

        if self.use_refinement:
            if training:
                out, aux_logits = self.refine_head(c2, coarse_logits, return_aux=True)
                out = F.interpolate(out, size=input_size,
                                    mode='bilinear', align_corners=False)
                aux_out = F.interpolate(aux_logits, size=input_size,
                                        mode='bilinear', align_corners=False)
                return out, aux_out, quality_info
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
    model = RONet_V13(num_classes=2)
    fused_input = torch.randn(2, 4, 512, 512)

    # --- Inference test ---
    model.eval()
    with torch.no_grad():
        output = model(fused_input, training=False)
    print(f"[Inference] output shape: {output.shape}")

    # --- Training test ---
    model.train()
    out, aux_out, quality_info = model(fused_input, training=True)
    print(f"[Training] main shape: {out.shape}, aux shape: {aux_out.shape}")
    if quality_info is not None:
        print(f"[Quality] alpha (RGB dom): {quality_info['alpha'].mean().item():.4f}, "
              f"beta (IR dom): {quality_info['beta'].mean().item():.4f}, "
              f"comp: {quality_info['comp'].mean().item():.4f}")

    # --- Parameter count ---
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params / 1e6:.2f}M")
    print(f"Trainable params: {trainable_params / 1e6:.2f}M")
