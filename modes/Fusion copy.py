import torch.nn as nn
import torch
from modes.GSE import GSE_V2_Physics  as GSEP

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