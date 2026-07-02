"""
RONet V9-V3 — Realtime + 4 Orthogonal Knowledge Modules
================================================================
4 modules work in 4 completely different mathematical domains:

  Module 1: SelectiveScan2D-Lite (SS2D-Lite) — Linear Sequence Scan Domain
    Inspired by VMamba (NeurIPS 2024 Spotlight) 2D Selective Scan
    Innovation: Pure PyTorch, 4-directional learnable gated depthwise conv
    Approximates selective propagation, O(N) linear complexity
    Applied at: c3 (128ch)

  Module 2: WaveletDualPath (WDP) — Wavelet Frequency Decomposition Domain
    Inspired by FcaNet (CVPR 2021) DCT freq attention + WaveCNet
    Innovation: Parameter-free Haar wavelet decomposition (LL/LH/HL/HH)
    Dual path: low-freq (structure) + high-freq (edge) with cross-attention
    Applied at: c2 (64ch)

  Module 3: SparseTokenGate (STG) — Sparse Query Aggregation Domain
    Inspired by SparseDrive (CVPR 2024) sparse scene representation
    Innovation: N=32 learnable sparse queries via cross-attention
    O(N*HW) replaces O(HW^2), each query captures one global pattern
    Applied at: c5 (512ch)

  Module 4: DeformableKernelFusion (DKF) — Deformable Kernel Space Domain
    Inspired by InternImage (CVPR 2023) + Deformable DETR (ICLR 2021)
    Innovation: Per-pixel 2D offset + dual gate (global+local) control
    Content-adaptive receptive field with gate-controlled contribution
    Applied at: c4 (256ch)

Realtime guarantees:
  - No self-attention O(HW^2), no FFT, no custom CUDA kernels
  - All depthwise/1x1 convs, minimal params
  - All modules are residual, stable training

References:
  [1] VMamba (NeurIPS 2024 Spotlight)
  [2] Mamba-2 (ICML 2024)
  [3] SparseDrive (CVPR 2024)
  [4] InternImage (CVPR 2023)
  [5] FcaNet (CVPR 2021)
  [6] WaveCNet (ICASSP 2020)
================================================================
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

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
#  Module 1: SelectiveScan2D-Lite (SS2D-Lite)
# ============================================================================
class SelectiveScan2D_Lite(nn.Module):
    def __init__(self, channels, kernel_size=7):
        super().__init__()
        c = channels
        pad_h = (0, kernel_size // 2)
        pad_v = (kernel_size // 2, 0)
        self.gate_proj = nn.Conv2d(c, c * 4, 1, bias=False)
        self.gate_sigmoid = nn.Sigmoid()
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
        B, C, H, W = x.shape
        gates = self.gate_proj(x.mean(dim=(2, 3), keepdim=True))
        gates = self.gate_sigmoid(gates)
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
#  Module 2: WaveletDualPath (WDP)
# ============================================================================
class HaarWaveletDecomp(nn.Module):
    """Parameter-free fixed Haar wavelet decomposition into (LL, LH, HL, HH)."""
    def __init__(self):
        super().__init__()
        ll = torch.tensor([[[[0.5, 0.5], [0.5, 0.5]]]], dtype=torch.float32)
        lh = torch.tensor([[[[-0.5, 0.5], [-0.5, 0.5]]]], dtype=torch.float32)
        hl = torch.tensor([[[[-0.5, -0.5], [0.5, 0.5]]]], dtype=torch.float32)
        hh = torch.tensor([[[[0.5, -0.5], [-0.5, 0.5]]]], dtype=torch.float32)
        # shape per filter: (1, 1, 2, 2)
        self.register_buffer('weight', torch.cat([ll, lh, hl, hh], dim=0))  # (4, 1, 2, 2)

    def forward(self, x):
        B, C, H, W = x.shape
        # Expand: (4,1,2,2) -> (4C,1,2,2) so groups=C works correctly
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
#  Module 3: SparseTokenGate (STG)
# ============================================================================
class SparseTokenGate(nn.Module):
    def __init__(self, channels, n_queries=32):
        super().__init__()
        c = channels
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(n_queries, c) * 0.02)
        self.q_proj = nn.Linear(c, c, bias=False)
        self.k_proj = nn.Conv2d(c, c, 1, bias=False)
        self.v_proj = nn.Conv2d(c, c, 1, bias=False)
        self.query_self_attn = nn.MultiheadAttention(
            c, num_heads=min(4, c // 16), batch_first=True
        )
        self.query_norm = nn.LayerNorm(c)
        self.space_gate = nn.Sequential(
            nn.Conv2d(c, max(c // 8, 8), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(c // 8, 8), 1, 1),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.queries.unsqueeze(0).expand(B, -1, -1)
        q = self.q_proj(q)
        k = self.k_proj(x).flatten(2).permute(0, 2, 1)
        v = self.v_proj(x).flatten(2).permute(0, 2, 1)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        q2 = self.query_norm(q + attn_out)
        q2, _ = self.query_self_attn(q2, q2, q2)
        q2 = self.query_norm(attn_out + q2)
        query_feat = q2.mean(dim=1, keepdim=True).permute(0, 2, 1)
        gate = self.space_gate(x)
        global_ctx = F.interpolate(
            query_feat.view(B, C, 1, 1), size=(H, W), mode='nearest'
        )
        out = x + global_ctx * gate
        return self.relu(self.out_proj(out))

# ============================================================================
#  Module 4: DeformableKernelFusion (DKF)
# ============================================================================
class DeformableKernelFusion(nn.Module):
    """Module 4: Deformable Kernel Fusion — content-adaptive spatial receptive field."""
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
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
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
        offsets_flat = self.offset_net(x)
        offsets = offsets_flat.view(B, K, 2, H, W)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype),
            indexing='ij',
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
        offset_norm = offsets.permute(0, 1, 3, 4, 2)  # (B, K, H, W, 2)
        scale = torch.tensor([2.0 / W, 2.0 / H], device=x.device, dtype=x.dtype)
        offset_norm = offset_norm * scale.view(1, 1, 1, 1, 2)
        offset_norm = torch.clamp(offset_norm, -0.9, 0.9)
        sampled_list = []
        for k in range(K):
            grid_k = base_grid.unsqueeze(0) + offset_norm[:, k]
            grid_k = grid_k.clamp(-1, 1)
            s = F.grid_sample(x, grid_k, mode='bilinear', padding_mode='zeros', align_corners=False)
            sampled_list.append(s)
        sampled = torch.stack(sampled_list, dim=2)  # (B, C, K, H, W)
        g_global = self.global_gate(x).view(B, 1, K, 1, 1)
        g_local = self.local_gate(x).view(B, 1, K, H, W)
        gate = g_global * g_local
        sampled_gated = sampled * gate  # (B, C, K, H, W)
        out = sampled_gated.sum(dim=2)  # (B, C, H, W)
        out = self.refine(out)
        return self.relu(out + x)

# ============================================================================
#  Backbone, Decoder, Modal Branch (reused from V9)
# ============================================================================
def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
    layers = [block(in_ch, out_ch, stride, dilation)]
    for _ in range(1, num_blocks):
        layers.append(block(out_ch * block.expansion, out_ch, 1, dilation))
    return nn.Sequential(*layers)

class Main4ChBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvBNReLU(4, 32, 3, 2, 1), ConvBNReLU(32, 32, 3, 1, 1), ConvBNReLU(32, 64, 3, 1, 1))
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
        self.stem = nn.Sequential(ConvBNReLU(in_channels, 32, 3, 2, 1), ConvBNReLU(32, 32, 3, 1, 1), ConvBNReLU(32, 64, 3, 1, 1))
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
        self.refine = nn.Sequential(ConvBNReLU(out_ch * 2, out_ch, 3, padding=1), ConvBNReLU(out_ch, out_ch, 3, padding=1))
    def forward(self, x, skip):
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:], mode='bilinear', align_corners=False)
        return self.refine(torch.cat([x_up, self.conv_skip(skip)], dim=1))

# ============================================================================
#  Main Model: RONet_V9_V3
# ============================================================================
class RONet_V9_V3(nn.Module):
    """
    4 orthogonal modules at 4 levels:
      c2 (64ch)  -> WDP   (WaveletDualPath)      — edge+structure preservation
      c3 (128ch) -> SS2D   (SelectiveScan2D_Lite)  — global context
      c4 (256ch) -> DKF   (DeformableKernelFusion) — spatial adaptation
      c5 (512ch) -> STG   (SparseTokenGate)        — long-range dependency
    """
    def __init__(
        self,
        num_classes=2,
        use_modal_branches: bool = True,
        use_ssd2: bool = True,
        use_wdp: bool = True,
        use_dkf: bool = True,
        use_stg: bool = True,
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()
        self.use_modal_branches = use_modal_branches
        self.use_ssd2 = use_ssd2
        self.use_wdp = use_wdp
        self.use_dkf = use_dkf
        self.use_stg = use_stg
        if self.use_modal_branches:
            self.rgb_branch = LightModalBranch(in_channels=3)
            self.ir_branch = LightModalBranch(in_channels=1)
            self.gate_c2 = ResModalGate(64)
            self.gate_c3 = ResModalGate(128)
        if self.use_wdp:
            self.wdp_c2 = WaveletDualPath(64)
        if self.use_ssd2:
            self.ssd2_c3 = SelectiveScan2D_Lite(128, kernel_size=7)
        if self.use_dkf:
            self.dkf_c4 = DeformableKernelFusion(256, n_points=4)
        if self.use_stg:
            self.stg_c5 = SparseTokenGate(512, n_queries=32)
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
        if self.use_wdp:
            c2 = self.wdp_c2(c2)
        if self.use_ssd2:
            c3 = self.ssd2_c3(c3)
        if self.use_dkf:
            c4 = self.dkf_c4(c4)
        if self.use_stg:
            c5 = self.stg_c5(c5)
        d5 = self.dec_c5(c5, c4)
        d4 = self.dec_c4(d5, c3)
        d3 = self.dec_c3(d4, c2)
        d3 = self.bu_refine(d3)
        coarse_logits = self.head(d3)
        out = F.interpolate(coarse_logits, scale_factor=4, mode='bilinear', align_corners=False)
        return out

if __name__ == "__main__":
    model = RONet_V9_V3(num_classes=2)
    fused_input = torch.randn(2, 4, 512, 512)
    output = model(fused_input)
    print(f"Output shape: {output.shape}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params / 1e6:.2f}M")
    print(f"Ablation: modal={model.use_modal_branches}, SS2D={model.use_ssd2}, WDP={model.use_wdp}, DKF={model.use_dkf}, STG={model.use_stg}")
    target = torch.randint(0, 2, (2, 512, 512))
    loss = F.cross_entropy(output, target)
    loss.backward()
    print(f"Backward OK, loss={loss.item():.4f}")

    # Speed benchmark
    import time
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    dummy = torch.randn(1, 4, 512, 512, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        N = 50
        for _ in range(N):
            _ = model(dummy)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
    fps = N / (t1 - t0)
    lat = (t1 - t0) / N * 1000
    print(f"Speed: {fps:.1f} FPS, {lat:.1f} ms/frame @ 640x512, GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Ablation: all modules off
    model_light = RONet_V9_V3(num_classes=2, use_modal_branches=False, use_ssd2=False, use_wdp=False, use_dkf=False, use_stg=False)
    light_params = sum(p.numel() for p in model_light.parameters())
    print(f"Light params (all off): {light_params / 1e6:.2f}M")
