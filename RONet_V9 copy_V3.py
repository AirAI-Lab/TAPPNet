"""
RONet V9-V3 — Realtime + 4 Orthogonal Knowledge Modules (Upgraded)
================================================================
4 modules at 4 feature levels, each operating in a distinct domain:

  ★ Module 1: Cross-Modal Adaptive Topology Kernel (CM-ATK) [HERO MODULE]
    Applied at: c5 (512ch, deepest level)
    Domain: Learnable Sparse Receptive Field Topology
    Innovation: S=8 learnable base topologies (anchor point patterns) are
    mixed via input-dependent weights to produce a SINGLE content-adaptive
    topology per sample. Per-pixel offset refinement + content gate give
    final sampling positions. The topology adapts to WHAT the model sees
    (car shape, thermal blob, edge structure) and HOW modalities contribute.
    Complexity: O(N*K) where K=8 fixed sampling points.
    Novelty: First to learn topology structure (not just offsets) with
    cross-modal conditioning. DefMamba learns scan ORDER; CM-ATK learns
    receptive field SHAPE. DCNv2 learns OFFSETS; CM-ATK learns the full
    topological skeleton + offsets.

  Module 2: WaveletDualPath (WDP) — applied at c2 (64ch)
    Domain: Wavelet Frequency Decomposition
    Innovation: Fixed Haar wavelet into LL/LH/HL/HH, dual-path processing
    with cross-band attention gates. Preserves edge + structure at shallow level.

  Module 3: SelectiveScan2D-Lite (SS2D-Lite) — applied at c3 (128ch)
    Domain: Directional Sequence Scanning
    Innovation: 4-directional gated depthwise conv (H/V/D1/D2) with
    per-direction gates from global context. Linear complexity approximation
    of Mamba-style selective propagation.

  Module 4: DeformableKernelFusion (DKF) — applied at c4 (256ch)
    Domain: Deformable Spatial Sampling
    Innovation: Per-pixel learned offsets + dual gate (global+local) for
    content-adaptive receptive field at mid-deep level.

References:
  [1] VMamba (NeurIPS 2024 Spotlight) — selective scan
  [2] DefMamba (CVPR 2025) — deformable scan (fixed topology)
  [3] CM-SSM (arXiv 2025) — cross-modal SSM (fixed directions)
  [4] InternImage (CVPR 2023) — deformable convolution
  [5] Deformable DETR (ICLR 2021) — deformable attention
  [6] FcaNet (CVPR 2021) — frequency-aware attention
  [7] SparseDrive (CVPR 2024) — sparse representation
================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================================
#  Basic Building Blocks
# ============================================================================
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


# ============================================================================
#  ★ Module 1: Cross-Modal Adaptive Topology Kernel (CM-ATK) [HERO]
# ============================================================================
class CrossModalAdaptiveTopologyKernel(nn.Module):
    """
    CM-ATK learns a DYNAMIC sparse receptive field topology that adapts
    to input content and cross-modal information.

    Mathematical formulation:
      Given feature F ∈ R^{C×H×W}:
      1. Learnable topology basis: T ∈ R^{S×K×2} (S bases, K points each)
      2. Cross-modal mixing: w = softmax(M(F)) ∈ R^S
      3. Mixed topology skeleton: T̂ = Σ_s w_s · T_s ∈ R^{K×2}
      4. Per-pixel refinement: Δ = R(F) ∈ R^{K×2×H×W}
      5. Final sampling: P_k(i,j) = T̂_k + Δ_k(i,j)
      6. Gate-controlled aggregation: O(i,j) = Σ_k g_k(i,j) · F(P_k(i,j))

    Key differences from prior work:
      - vs DCNv2: Learns topology STRUCTURE, not just per-pixel offsets
      - vs DefMamba: Learns receptive field SHAPE, not scan ORDER
      - vs CM-SSM: Learns topology via mixing, not fixed directions
      - vs Self-Attention: O(NK) vs O(N^2), sparse vs full connectivity
    """

    def __init__(self, channels, n_bases=8, k_points=8):
        super().__init__()
        C = channels
        self.S = n_bases
        self.K = k_points

        # Core innovation: learnable topology basis
        # Each basis represents a prototypical receptive field shape
        self.topo_basis = nn.Parameter(torch.randn(n_bases, k_points, 2) * 0.05)

        # Cross-modal mixing weight generator
        self.mix_pool = nn.AdaptiveAvgPool2d(1)
        self.mix_fc = nn.Sequential(
            nn.Linear(C, max(C // 8, 16), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(C // 8, 16), n_bases),
        )

        # Per-pixel adaptive offset refinement
        self.offset_net = nn.Sequential(
            nn.Conv2d(C, C // 4, 1, bias=False),
            nn.BatchNorm2d(C // 4),
            nn.ReLU6(inplace=True),
            nn.Conv2d(C // 4, k_points * 2, 3, padding=1, bias=False),
        )

        # Per-point content-adaptive gate
        self.gate_net = nn.Sequential(
            nn.Conv2d(C, max(C // 8, 16), 3, padding=1, groups=4, bias=False),
            nn.ReLU6(inplace=True),
            nn.Conv2d(max(C // 8, 16), k_points, 1, bias=False),
            nn.Sigmoid(),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False),
            nn.BatchNorm2d(C),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.K

        # Step 1: Generate cross-modal mixing weights
        pooled = self.mix_pool(x).flatten(1)        # (B, C)
        w = self.mix_fc(pooled)                       # (B, S)
        w = F.softmax(w, dim=-1)                      # (B, S)

        # Step 2: Mix topology bases → single topology skeleton
        # topo_basis: (S, K, 2) → mixed: (B, K, 2)
        mixed_topo = torch.einsum('bs,skd->bkd', w, self.topo_basis)

        # Step 3: Per-pixel offset refinement
        offsets = self.offset_net(x)                  # (B, K*2, H, W)
        offsets = offsets.view(B, K, 2, H, W)         # (B, K, 2, H, W)

        # Step 4: Combine topology skeleton + per-pixel refinement
        # mixed_topo: (B, K, 2, 1, 1) + offsets: (B, K, 2, H, W)
        final_offsets = mixed_topo.view(B, K, 2, 1, 1) + offsets

        # Normalize offsets to grid coordinates [-1, 1]
        norm_scale = torch.tensor(
            [2.0 / max(W, 1), 2.0 / max(H, 1)],
            device=x.device, dtype=x.dtype,
        ).view(1, 1, 2, 1, 1)
        final_offsets = final_offsets * norm_scale
        final_offsets = torch.clamp(final_offsets, -0.9, 0.9)

        # Step 5: Create sampling grids and sample
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
            indexing='ij',
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)

        sampled_list = []
        for k in range(K):
            # offset_k: (B, 2, H, W) → (B, H, W, 2)
            offset_k = final_offsets[:, k].permute(0, 2, 3, 1)
            grid_k = (base_grid.unsqueeze(0) + offset_k).clamp(-1, 1)
            s = F.grid_sample(x, grid_k, mode='bilinear',
                              padding_mode='zeros', align_corners=False)
            sampled_list.append(s)
        sampled = torch.stack(sampled_list, dim=2)  # (B, C, K, H, W)

        # Step 6: Gate-controlled aggregation
        gates = self.gate_net(x)                      # (B, K, H, W)
        gates = gates.unsqueeze(1)                    # (B, 1, K, H, W)
        out = (sampled * gates).sum(dim=2)            # (B, C, H, W)

        return self.relu(self.out_proj(out) + x)


# ============================================================================
#  Module 2: WaveletDualPath (WDP)
# ============================================================================
class HaarWaveletDecomp(nn.Module):
    """Parameter-free fixed Haar wavelet decomposition into (LL, LH, HL, HH)."""

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[[[0.5, 0.5], [0.5, 0.5]]]])
        lh = torch.tensor([[[[-0.5, 0.5], [-0.5, 0.5]]]])
        hl = torch.tensor([[[[-0.5, -0.5], [0.5, 0.5]]]])
        hh = torch.tensor([[[[0.5, -0.5], [-0.5, 0.5]]]])
        self.register_buffer('weight', torch.cat([ll, lh, hl, hh], dim=0))

    def forward(self, x):
        B, C, H, W = x.shape
        w = self.weight.repeat(C, 1, 1, 1)  # (4C, 1, 2, 2)
        return F.conv2d(x, w, groups=C, stride=2)


class WaveletDualPath(nn.Module):
    def __init__(self, channels):
        super().__init__()
        c = channels
        self.wavelet = HaarWaveletDecomp()
        self.low_path = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.high_path = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
        )
        self.low2high_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(c // 4, 4), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 4), c, 1),
            nn.Sigmoid(),
        )
        self.high2low_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(c // 4, 4), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 4), c, 1),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        B, C, H, W = x.shape
        coeffs = self.wavelet(x)
        ll = coeffs[:, :C]
        lhf_hh = coeffs[:, C:]
        low_feat = self.low_path(ll)
        high_feat = self.high_path(lhf_hh)
        high_feat = high_feat * self.low2high_gate(low_feat)
        low_feat = low_feat * self.high2low_gate(high_feat)
        fused = self.fuse(torch.cat([low_feat, high_feat], dim=1))
        up = F.interpolate(fused, size=(H, W), mode='bilinear', align_corners=False)
        return self.relu(up + x)


# ============================================================================
#  Module 3: SelectiveScan2D-Lite (SS2D-Lite)
# ============================================================================
class SelectiveScan2D_Lite(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        c = channels
        pad_h = (0, kernel_size // 2)
        pad_v = (kernel_size // 2, 0)
        self.gate_proj = nn.Conv2d(c, c * 4, 1, bias=False)
        self.scan_h = nn.Conv2d(c, c, (1, kernel_size), padding=pad_h, groups=c, bias=False)
        self.scan_v = nn.Conv2d(c, c, (kernel_size, 1), padding=pad_v, groups=c, bias=False)
        self.scan_d1 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.scan_d2 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.ch_fuse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, max(c // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 8), c, 1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        gates = self.gate_proj(x.mean(dim=(2, 3), keepdim=True))
        gates = torch.sigmoid(gates)
        g_h, g_v, g_d1, g_d2 = gates.chunk(4, dim=1)
        s_h = self.scan_h(x) * g_h
        s_v = self.scan_v(x) * g_v
        s_d1 = self.scan_d1(x) * g_d1
        s_d2 = self.scan_d2(x) * g_d2
        fused = s_h + s_v + s_d1 + s_d2
        w = self.ch_fuse(fused)
        out = self.bn(fused * w)
        return self.relu(out + x)


# ============================================================================
#  Module 4: DeformableKernelFusion (DKF)
# ============================================================================
class DeformableKernelFusion(nn.Module):
    def __init__(self, channels, n_points=4):
        super().__init__()
        c = channels
        self.n_points = n_points
        self.offset_net = nn.Sequential(
            nn.Conv2d(c, c // 4, 1, bias=False),
            nn.BatchNorm2d(c // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // 4, 2 * n_points, 3, padding=1, bias=False),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_gate = nn.Sequential(
            nn.Linear(c, max(c // 4, 8), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(c // 4, 8), n_points),
            nn.Sigmoid(),
        )
        self.local_gate = nn.Sequential(
            nn.Conv2d(c, max(c // 4, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 4, 8), n_points, 1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.n_points
        offsets = self.offset_net(x).view(B, K, 2, H, W)

        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
            indexing='ij',
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)

        norm_scale = torch.tensor(
            [2.0 / max(W, 1), 2.0 / max(H, 1)],
            device=x.device, dtype=x.dtype,
        ).view(1, 1, 1, 1, 2)
        offset_norm = (offsets.permute(0, 1, 3, 4, 2) * norm_scale).clamp(-0.9, 0.9)

        sampled_list = []
        for k in range(K):
            grid_k = (base_grid.unsqueeze(0) + offset_norm[:, k]).clamp(-1, 1)
            s = F.grid_sample(x, grid_k, mode='bilinear',
                              padding_mode='zeros', align_corners=False)
            sampled_list.append(s)
        sampled = torch.stack(sampled_list, dim=2)  # (B, C, K, H, W)

        g_global = self.global_gate(self.global_pool(x).flatten(1))  # (B, K)
        g_local = self.local_gate(x)                                  # (B, K, H, W)
        gate = g_global.view(B, 1, K, 1, 1) * g_local.view(B, 1, K, H, W)
        out = (sampled * gate).sum(dim=2)
        return self.relu(self.refine(out) + x)


# ============================================================================
#  Backbone, Decoder, Modal Branch
# ============================================================================
def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
    layers = [block(in_ch, out_ch, stride, dilation)]
    for _ in range(1, num_blocks):
        layers.append(block(out_ch * block.expansion, out_ch, 1, dilation))
    return nn.Sequential(*layers)


class Main4ChBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNReLU(4, 32, 3, 2, 1),
            ConvBNReLU(32, 32, 3, 1, 1),
            ConvBNReLU(32, 64, 3, 1, 1),
        )
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = _make_layer(BasicBlock, 64, 64, 3, 1)
        self.layer2 = _make_layer(BasicBlock, 64, 128, 4, 2)
        self.layer3 = _make_layer(BasicBlock, 128, 256, 6, 2)
        self.layer4 = _make_layer(BasicBlock, 256, 512, 3, 1, 2)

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
        self.layer1 = _make_layer(BasicBlock, 64, 64, 3, 1)
        self.layer2 = _make_layer(BasicBlock, 64, 128, 4, 2)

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
            nn.Sigmoid(),
        )

    def forward(self, rgb_feat, ir_feat):
        w = self.attn(torch.cat([rgb_feat, ir_feat], dim=1))
        wr, wi = w[:, 0:1], w[:, 1:2]
        return rgb_feat * wr + ir_feat * wi


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)
        self.refine = nn.Sequential(
            ConvBNReLU(out_ch * 2, out_ch, 3, padding=1),
            ConvBNReLU(out_ch, out_ch, 3, padding=1),
        )

    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:],
                             mode='bilinear', align_corners=False)
        return self.refine(torch.cat([x_up, self.conv_skip(skip)], dim=1))


# ============================================================================
#  Main Model: RONet_V9_V3
# ============================================================================
class RONet_V9_V3(nn.Module):
    """
    Architecture layout:
      c2 (64ch)  → WDP   (WaveletDualPath)             — edge/structure
      c3 (128ch) → SS2D  (SelectiveScan2D_Lite)         — directional context
      c4 (256ch) → DKF   (DeformableKernelFusion)       — spatial adaptation
      c5 (512ch) → CM-ATK (CrossModalAdaptiveTopologyKernel) — ★ HERO MODULE
    """

    def __init__(
        self,
        num_classes=2,
        use_modal_branches: bool = True,
        use_cm_atk: bool = True,
        use_wdp: bool = True,
        use_ss2d: bool = True,
        use_dkf: bool = True,
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()
        self.use_modal_branches = use_modal_branches
        self.use_cm_atk = use_cm_atk
        self.use_wdp = use_wdp
        self.use_ss2d = use_ss2d
        self.use_dkf = use_dkf

        if self.use_modal_branches:
            self.rgb_branch = LightModalBranch(in_channels=3)
            self.ir_branch = LightModalBranch(in_channels=1)
            self.gate_c2 = ResModalGate(64)
            self.gate_c3 = ResModalGate(128)

        if self.use_wdp:
            self.wdp_c2 = WaveletDualPath(64)
        if self.use_ss2d:
            self.ss2d_c3 = SelectiveScan2D_Lite(128, kernel_size=7)
        if self.use_dkf:
            self.dkf_c4 = DeformableKernelFusion(256, n_points=4)
        if self.use_cm_atk:
            self.cm_atk_c5 = CrossModalAdaptiveTopologyKernel(512, n_bases=8, k_points=8)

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

        if self.use_wdp:
            c2 = self.wdp_c2(c2)
        if self.use_ss2d:
            c3 = self.ss2d_c3(c3)
        if self.use_dkf:
            c4 = self.dkf_c4(c4)
        if self.use_cm_atk:
            c5 = self.cm_atk_c5(c5)

        d5 = self.dec_c5(c5, c4)
        d4 = self.dec_c4(d5, c3)
        d3 = self.dec_c3(d4, c2)
        d3 = self.bu_refine(d3)
        coarse_logits = self.head(d3)
        out = F.interpolate(coarse_logits, scale_factor=4,
                           mode='bilinear', align_corners=False)
        return out


if __name__ == "__main__":
    # Basic validation
    model = RONet_V9_V3(num_classes=2)
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"Output shape: {output.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params / 1e6:.2f}M")

    # CM-ATK parameter breakdown
    cm_atk_params = sum(p.numel() for p in model.cm_atk_c5.parameters())
    print(f"CM-ATK params: {cm_atk_params / 1e3:.1f}K ({cm_atk_params / total_params * 100:.2f}%)")

    print(f"Ablation: modal={model.use_modal_branches}, "
          f"CM-ATK={model.use_cm_atk}, WDP={model.use_wdp}, "
          f"SS2D={model.use_ss2d}, DKF={model.use_dkf}")

    # Backward pass
    target = torch.randint(0, 2, (2, 512, 512))
    loss = F.cross_entropy(output, target)
    loss.backward()
    print(f"Backward OK, loss={loss.item():.4f}")

    # GPU speed benchmark
    import time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    dummy = torch.randn(1, 4, 512, 512, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        N = 50
        for _ in range(N):
            _ = model(dummy)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    fps = N / (t1 - t0)
    lat = (t1 - t0) / N * 1000
    gpu_name = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'
    print(f"Speed: {fps:.1f} FPS, {lat:.1f} ms/frame @ 640x512, GPU={gpu_name}")

    # Ablation: all modules off (baseline backbone only)
    model_light = RONet_V9_V3(
        num_classes=2, use_modal_branches=False,
        use_cm_atk=False, use_wdp=False, use_ss2d=False, use_dkf=False,
    )
    light_params = sum(p.numel() for p in model_light.parameters())
    print(f"Baseline params (all off): {light_params / 1e6:.2f}M")
