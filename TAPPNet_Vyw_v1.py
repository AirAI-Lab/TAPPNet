import torch
import torch.nn as nn
import torch.nn.functional as F

from modes.Sub_Branch import EnhancedModalBranch as EMB
from modes.GSE import GSE_V2_Physics as GSEP
from modes.Fusion import AdaptiveModalFusion as AMF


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


# ========================== V13 Backbone ==========================
class Main4ChBackbone(nn.Module):
    """4-channel (RGB+IR) main backbone. 修复：layer4移除过大膨胀，适配航拍小目标"""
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
        # 修复1：layer4膨胀系数从2改为1，避免小目标感受野过剩；若需保留大感受野可改回2
        self.layer4 = _make_layer(BasicBlock, 256, 512, 2, 1, dilation=1)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5


# ========================== Modality Quality Assessor ==========================
class ModalityQualityAssessor(nn.Module):
    """评估双模态信息质量，输出自适应权重"""
    def __init__(self, channels):
        super().__init__()
        c = channels

        self.grad_conv = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.stat_proj = nn.Sequential(
            nn.Conv2d(c * 2, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU6(inplace=True),
        )
        self.quality_mlp = nn.Sequential(
            nn.Linear(c * 2 + 2, max(c // 2, 16)),
            nn.ReLU(inplace=True),
            nn.Linear(max(c // 2, 16), 3),
        )

    def forward(self, rgb_feat, ir_feat):
        rgb_grad = self.grad_conv(rgb_feat).abs().mean(dim=1, keepdim=True)
        ir_grad = self.grad_conv(ir_feat).abs().mean(dim=1, keepdim=True)
        rgb_energy = F.adaptive_avg_pool2d(rgb_grad, 1)
        ir_energy = F.adaptive_avg_pool2d(ir_grad, 1)

        rgb_mean = rgb_feat.mean(dim=(2, 3), keepdim=True)
        ir_mean = ir_feat.mean(dim=(2, 3), keepdim=True)
        rgb_var = rgb_feat.var(dim=(2, 3), keepdim=True)
        ir_var = ir_feat.var(dim=(2, 3), keepdim=True)

        rgb_stats = torch.cat([rgb_mean, rgb_var], dim=1)
        ir_stats = torch.cat([ir_mean, ir_var], dim=1)
        rgb_stat_feat = self.stat_proj(rgb_stats).mean(dim=(2, 3))
        ir_stat_feat = self.stat_proj(ir_stats).mean(dim=(2, 3))

        quality_signals = torch.cat([
            rgb_stat_feat, ir_stat_feat,
            rgb_energy.flatten(1), ir_energy.flatten(1),
        ], dim=1)
        scores = self.quality_mlp(quality_signals)

        modality_scores = scores[:, :2]
        dominance = F.softmax(modality_scores, dim=1)
        alpha = dominance[:, 0:1].unsqueeze(-1).unsqueeze(-1)
        beta = dominance[:, 1:2].unsqueeze(-1).unsqueeze(-1)

        comp = torch.sigmoid(scores[:, 2:3]).unsqueeze(-1).unsqueeze(-1)
        return alpha, beta, comp


# ========================== Quality-Aware AttDecoderBlock ==========================
class QualityAwareAttDecoderBlock(nn.Module):
    """质量感知注意力解码块"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)

        self.skip_attn = nn.Sequential(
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
        x_up = F.interpolate(self.conv_up(x), skip.shape[2:],
                             mode='bilinear', align_corners=False)
        skip_w = self.conv_skip(skip)

        if alpha is not None and beta is not None:
            H, W = x_up.shape[2:]
            quality_map = torch.cat([alpha, beta], dim=1).expand(-1, -1, H, W)
            attn_input = torch.cat([x_up, skip_w, quality_map], dim=1)
        else:
            # 修复2：无质量分数时补零，统一使用单一支路，避免双支路冗余
            attn_input = torch.cat([x_up, skip_w, torch.zeros_like(x_up[:, :2])], dim=1)
        attn = self.skip_attn(attn_input)
        skip_w = skip_w * attn
        return self.refine(torch.cat([x_up, skip_w], dim=1))


# ========================== RONet V13 (修复版) ==========================
class TAPPNet(nn.Module):
    def __init__(
        self,
        num_classes=6,
        use_enhanced_branches: bool = True,
        use_quality_assessor: bool = True,
        use_adaptive_fusion: bool = True,
        use_gsep: bool = True,
        use_quality_decoder: bool = True,
        fuse_weight: float = 0.5,  # 融合特征加权系数，控制幅值放大
    ):
        super().__init__()
        self.main_backbone = Main4ChBackbone()
        self.fuse_weight = fuse_weight

        # --- 模态分支 ---
        self.use_enhanced_branches = use_enhanced_branches
        if self.use_enhanced_branches:
            self.rgb_branch = EMB(in_channels=3)
            self.ir_branch = EMB(in_channels=1)

        # --- 质量评估 ---
        self.use_quality_assessor = use_quality_assessor
        if self.use_quality_assessor:
            self.quality_assessor = ModalityQualityAssessor(128)

        # --- 自适应融合 ---
        self.use_adaptive_fusion = use_adaptive_fusion
        if self.use_adaptive_fusion:
            self.fusion_c2 = AMF(64)
            self.fusion_c3 = AMF(128)
            self.fusion_c4 = AMF(256)  # 修复3：新增c4层融合，利用模态分支c4，避免浪费

        # --- GSE 形状增强 ---
        self.use_gsep = use_gsep
        if self.use_gsep:
            # 修复4：移除c2层GSE（浅层噪声多），保留c3、c4层，c5深层不加GSE避免语义失真
            self.gsep_c3 = GSEP(128)
            self.gsep_c4 = GSEP(256)

        # --- 解码器 ---
        self.use_quality_decoder = use_quality_decoder
        self.dec_c5 = QualityAwareAttDecoderBlock(512, 256, 256)
        self.dec_c4 = QualityAwareAttDecoderBlock(256, 128, 128)
        self.dec_c3 = QualityAwareAttDecoderBlock(128, 64, 64)

        # 修复5：bu_refine补齐BN和激活，保证特征稳定
        self.bu_refine = nn.Sequential(
            ConvBNReLU(64, 64, 3, padding=1),
            ConvBNReLU(64, 64, 3, padding=1),
        )
        self.coarse_head = nn.Sequential(
            ConvBNReLU(64, 32, 3, padding=1),
            nn.Conv2d(32, num_classes, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, fused, training=False):
        rgb = fused[:, 0:3, :, :]
        ir = fused[:, 3:4, :, :]

        # --- 主骨干 ---
        c2, c3, c4, c5 = self.main_backbone(fused)

        # --- 模态分支 + 质量评估 + 自适应融合 ---
        alpha, beta, comp = None, None, None
        if self.use_enhanced_branches:
            rgb_c2, rgb_c3, rgb_c4 = self.rgb_branch(rgb)
            ir_c2, ir_c3, ir_c4 = self.ir_branch(ir)

            # 质量评估
            if self.use_quality_assessor:
                alpha, beta, comp = self.quality_assessor(rgb_c3, ir_c3)

            # 自适应融合 + 加权叠加（控制幅值放大）
            if self.use_adaptive_fusion:
                if alpha is None:
                    alpha = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
                    beta = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
                    comp = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
                
                # 修复6：融合特征加权叠加，避免全量相加导致幅值翻倍
                fused_c2 = self.fusion_c2(rgb_c2, ir_c2, alpha, beta, comp)
                c2 = c2 + fused_c2 * self.fuse_weight
                
                fused_c3 = self.fusion_c3(rgb_c3, ir_c3, alpha, beta, comp)
                c3 = c3 + fused_c3 * self.fuse_weight
                
                fused_c4 = self.fusion_c4(rgb_c4, ir_c4, alpha, beta, comp)
                c4 = c4 + fused_c4 * self.fuse_weight

        # --- 形状增强 ---
        if self.use_gsep:
            # c2 不加GSE，避免浅层噪声放大
            c3 = self.gsep_c3(c3)
            c4 = self.gsep_c4(c4)
            # c5 不加GSE，保留纯语义特征，避免形状过拟合

        # --- 解码 ---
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
        main_out = F.interpolate(coarse_logits, scale_factor=4,
                                  mode='bilinear', align_corners=False)

        if training:
            # 修复7：移除detach，恢复深监督梯度回传
            aux_out = F.interpolate(self.coarse_head(d3), scale_factor=4,
                                     mode='bilinear', align_corners=False)
            _one = fused.new_ones(fused.shape[0], 1, 1, 1)
            quality_info = {
                'alpha': alpha if alpha is not None else _one * 0.5,
                'beta':  beta  if beta  is not None else _one * 0.5,
                'comp':  comp  if comp  is not None else _one * 0.5,
            }
            return main_out, aux_out, quality_info
        else:
            return main_out


# ========================== Test ==========================
if __name__ == "__main__":
    model = TAPPNet(num_classes=2)
    fused_input = torch.randn(2, 4, 512, 512)

    model.eval()
    with torch.no_grad():
        output = model(fused_input, training=False)
    print(f"[Inference] output shape: {output.shape}")

    model.train()
    out_main, out_aux, quality = model(fused_input, training=True)
    print(f"[Training] main shape: {out_main.shape} , aux shape: {out_aux.shape}")
    print(f"[Training] alpha={quality['alpha'].mean().item():.3f}, beta={quality['beta'].mean().item():.3f}, comp={quality['comp'].mean().item():.3f}")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params / 1e6:.2f}M")
    print(f"Trainable params: {trainable_params / 1e6:.2f}M")










# """
# RONet V13 (Adaptive Modality-Aware) - DroneVehicle Day/Night Adaptive Fusion

# Design Philosophy (Motivation):
#   The DroneVehicle dataset contains both day and night imagery. At night,
#   infrared (thermal) channels carry strong vehicle signatures while visible
#   light is degraded; during daytime, visible light provides richer texture
#   and color cues. Additionally, environmental temperature affects how "hot"
#   IR targets appear relative to their surroundings. Rather than applying
#   a fixed fusion strategy, V13 introduces:

#   1. ModalityQualityAssessor: evaluates the information density/strength
#      of each modality (gradient energy + activation statistics) and outputs
#      dominance weights (which modality is more informative) plus a
#      complementarity score (how much both modalities contribute uniquely).

#   2. AdaptiveModalFusion: routes features through three pathways:
#      - Primary pathway: emphasizes the dominant modality
#      - Complementary pathway: captures difference/unique information
#      - Balanced pathway: equal-weight fusion as fallback
#      Final output is quality-weighted combination.

#   3. EnhancedModalBranch: deeper per-modality feature extractor with
#      GSE blocks, replacing the lightweight LightModalBranch from V12.

#   4. Quality-Aware Decoder: AttDecoderBlock receives quality scores to
#      dynamically adjust skip-connection attention.

# Changes from V12:
#   1. EnhancedModalBranch (replaces LightModalBranch): deeper + GSE
#   2. ModalityQualityAssessor: NEW - evaluates modality information strength
#   3. AdaptiveModalFusion (replaces EnhancedModalGate): quality-aware routing
#   4. QualityAwareAttDecoderBlock: quality-conditioned skip attention
#   5. Main4ChBackbone, GSE_V2, ViewAngleEncoder, AdaptiveRefinementHead
#      remain unchanged from V12
# """
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# from modes.Sub_Branch import EnhancedModalBranch as EMB
# from modes.GSE import GSE_V2_Physics as GSEP
# from modes.Fusion import AdaptiveModalFusion as AMF


# # ========================== Building Blocks ==========================
# class ConvBNReLU(nn.Module):
#     def __init__(self, in_ch, out_ch, ks=3, stride=1, padding=1, dilation=1, groups=1):
#         super().__init__()
#         self.conv = nn.Conv2d(in_ch, out_ch, ks, stride, padding,
#                                dilation=dilation, groups=groups, bias=False)
#         self.bn = nn.BatchNorm2d(out_ch)
#         self.relu = nn.ReLU6(inplace=True)

#     def forward(self, x):
#         return self.relu(self.bn(self.conv(x)))


# class BasicBlock(nn.Module):
#     expansion = 1

#     def __init__(self, in_ch, out_ch, stride=1, dilation=1):
#         super().__init__()
#         pad = dilation
#         self.conv1 = ConvBNReLU(in_ch, out_ch, 3, stride, pad, dilation)
#         self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, pad, dilation, bias=False)
#         self.bn2 = nn.BatchNorm2d(out_ch)
#         self.relu = nn.ReLU6(inplace=True)
#         self.downsample = None
#         if stride != 1 or in_ch != out_ch:
#             self.downsample = nn.Sequential(
#                 nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
#                 nn.BatchNorm2d(out_ch),
#             )

#     def forward(self, x):
#         identity = x
#         out = self.conv1(x)
#         out = self.bn2(self.conv2(out))
#         if self.downsample is not None:
#             identity = self.downsample(x)
#         out += identity
#         return self.relu(out)


# def _make_layer(block, in_ch, out_ch, num_blocks, stride=1, dilation=1):
#     layers = [block(in_ch, out_ch, stride, dilation)]
#     for _ in range(1, num_blocks):
#         layers.append(block(out_ch * block.expansion, out_ch, 1, dilation))
#     return nn.Sequential(*layers)



# # ========================== V13 Backbone (unchanged from V12) ==========================
# class Main4ChBackbone(nn.Module):
#     """4-channel (RGB+IR) main backbone. Identical to V12."""
#     def __init__(self):
#         super().__init__()
#         self.stem = nn.Sequential(
#             ConvBNReLU(4, 32, 3, 2, 1),
#             ConvBNReLU(32, 32, 3, 1, 1),
#             ConvBNReLU(32, 64, 3, 1, 1),
#         )
#         self.maxpool = nn.MaxPool2d(3, 2, 1)
#         self.layer1 = _make_layer(BasicBlock, 64, 64, 2, 1)
#         self.layer2 = _make_layer(BasicBlock, 64, 128, 3, 2)
#         self.layer3 = _make_layer(BasicBlock, 128, 256, 4, 2)
#         self.layer4 = _make_layer(BasicBlock, 256, 512, 2, 1, 2)

#     def forward(self, x):
#         c1 = self.stem(x)
#         c2 = self.maxpool(c1)
#         c2 = self.layer1(c2)
#         c3 = self.layer2(c2)
#         c4 = self.layer3(c3)
#         c5 = self.layer4(c4)
#         return c2, c3, c4, c5


# # ========================== V13 NEW: Modality Quality Assessor ==========================
# class ModalityQualityAssessor(nn.Module):
#     """
#     Evaluates the information density and usefulness of each modality.

#     Motivation:
#       - Night scenes: IR carries strong thermal signatures, visible is dark -> IR dominant
#       - Day scenes: visible light has richer texture/color -> RGB dominant
#       - Hot environments: IR background is noisy, visible might be clearer -> context dependent
#       - Complementary: both modalities provide unique non-redundant information

#     Architecture:
#       1. Gradient Energy Module: local gradient magnitude per modality measures
#          structural information density (sharper edges = more useful features).
#       2. Activation Statistics Module: channel-wise mean+variance captures
#          signal strength and diversity of features.
#       3. Learnable Quality Scorer: MLP combines gradient energy + statistics
#          into per-modality quality scores.
#       4. Complementarity Estimator: measures how much each modality provides
#          unique (non-overlapping) information.

#     Outputs:
#       alpha: RGB dominance weight [B, 1, 1, 1]  (higher = RGB more informative)
#       beta:  IR dominance weight  [B, 1, 1, 1]  (higher = IR more informative)
#       comp: complementarity score  [B, 1, 1, 1]  (higher = both contribute uniquely)
#     """
#     def __init__(self, channels):
#         super().__init__()
#         c = channels

#         # Gradient energy extraction (depthwise, lightweight)
#         self.grad_conv = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)

#         # Activation statistics processing
#         self.stat_proj = nn.Sequential(
#             nn.Conv2d(c * 2, c, 1, bias=False),
#             nn.BatchNorm2d(c),
#             nn.ReLU6(inplace=True),
#         )

#         # Global quality scorer
#         self.quality_mlp = nn.Sequential(
#             nn.Linear(c * 2 + 2, max(c // 2, 16)),
#             nn.ReLU(inplace=True),
#             nn.Linear(max(c // 2, 16), 3),  # [rgb_score, ir_score, comp_score]
#         )

#     def forward(self, rgb_feat, ir_feat):
#         # 1. Gradient energy: |conv(features)| as proxy for structural info density
#         rgb_grad = self.grad_conv(rgb_feat).abs().mean(dim=1, keepdim=True)
#         ir_grad = self.grad_conv(ir_feat).abs().mean(dim=1, keepdim=True)
#         rgb_energy = F.adaptive_avg_pool2d(rgb_grad, 1)  # [B, 1, 1, 1]
#         ir_energy = F.adaptive_avg_pool2d(ir_grad, 1)

#         # 2. Activation statistics: mean + variance per modality
#         rgb_mean = rgb_feat.mean(dim=(2, 3), keepdim=True)
#         ir_mean = ir_feat.mean(dim=(2, 3), keepdim=True)
#         rgb_var = rgb_feat.var(dim=(2, 3), keepdim=True)
#         ir_var = ir_feat.var(dim=(2, 3), keepdim=True)

#         rgb_stats = torch.cat([rgb_mean, rgb_var], dim=1)  # [B, 2C, 1, 1]
#         ir_stats = torch.cat([ir_mean, ir_var], dim=1)
#         rgb_stat_feat = self.stat_proj(rgb_stats).mean(dim=(2, 3))  # [B, C]
#         ir_stat_feat = self.stat_proj(ir_stats).mean(dim=(2, 3))

#         # 3. Combine gradient energy + statistics for quality scoring
#         # Concatenate stat features [B, C*2] and energy scalars [B, 2]
#         quality_signals = torch.cat([
#             rgb_stat_feat, ir_stat_feat,           # [B, C*2]
#             rgb_energy.flatten(1), ir_energy.flatten(1),  # [B, 2]
#         ], dim=1)
#         scores = self.quality_mlp(quality_signals)  # [B, 3]

#         # 4. Normalize modality dominance via softmax
#         modality_scores = scores[:, :2]  # [B, 2]
#         dominance = F.softmax(modality_scores, dim=1)
#         alpha = dominance[:, 0:1].unsqueeze(-1).unsqueeze(-1)  # RGB dominance [B, 1, 1, 1]
#         beta = dominance[:, 1:2].unsqueeze(-1).unsqueeze(-1)   # IR dominance  [B, 1, 1, 1]

#         # Complementarity score
#         comp = torch.sigmoid(scores[:, 2:3]).unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]

#         return alpha, beta, comp



# # ========================== V13 NEW: Quality-Aware AttDecoderBlock ==========================
# class QualityAwareAttDecoderBlock(nn.Module):
#     """
#     Attention-Gated Skip Decoder with quality-conditioned skip weights.

#     Enhancement over V12's AttDecoderBlock:
#       - Receives modality quality scores (alpha, beta) to adjust how much
#         skip features from each modality contribute to the fusion
#       - When alpha (RGB dominant) is high, skip features originating from
#         RGB-rich processing receive a boost
#       - The quality scores modulate the channel attention dynamically
#     """
#     def __init__(self, in_ch, skip_ch, out_ch):
#         super().__init__()
#         self.conv_up = nn.Conv2d(in_ch, out_ch, 1, bias=False)
#         self.conv_skip = nn.Conv2d(skip_ch, out_ch, 1, bias=False)

#         # Without quality: [x_up, skip_w] -> 2*out_ch channels
#         self.skip_attn_base = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(out_ch * 2, max(out_ch // 4, 8), 1, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(max(out_ch // 4, 8), out_ch, 1),
#             nn.Sigmoid(),
#         )
#         # With quality: [x_up, skip_w, alpha, beta] -> 2*out_ch+2 channels
#         self.skip_attn_quality = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(out_ch * 2 + 2, max(out_ch // 4, 8), 1, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(max(out_ch // 4, 8), out_ch, 1),
#             nn.Sigmoid(),
#         )

#         self.refine = nn.Sequential(
#             ConvBNReLU(out_ch * 2, out_ch, 3, padding=1),
#             ConvBNReLU(out_ch, out_ch, 3, padding=1),
#         )

#     def forward(self, x, skip, alpha=None, beta=None):
#         """
#         Args:
#             x:     decoder feature [B, in_ch, H, W]
#             skip:  skip connection feature [B, skip_ch, H, W]
#             alpha: RGB dominance [B, 1, 1, 1] (optional)
#             beta:  IR dominance  [B, 1, 1, 1] (optional)
#         """
#         x_up = F.interpolate(self.conv_up(x), skip.shape[2:],
#                              mode='bilinear', align_corners=False)
#         skip_w = self.conv_skip(skip)

#         # Build attention input with optional quality conditioning
#         if alpha is not None and beta is not None:
#             # Expand quality scores to match spatial dims
#             H, W = x_up.shape[2:]
#             quality_map = torch.cat([alpha, beta], dim=1)  # [B, 2, 1, 1]
#             quality_map = quality_map.expand(-1, -1, H, W)  # [B, 2, H, W]
#             attn_input = torch.cat([x_up, skip_w, quality_map], dim=1)
#             attn = self.skip_attn_quality(attn_input)
#         else:
#             attn_input = torch.cat([x_up, skip_w], dim=1)
#             attn = self.skip_attn_base(attn_input)
#         skip_w = skip_w * attn
#         return self.refine(torch.cat([x_up, skip_w], dim=1))


# # ========================== RONet V13 (Adaptive Modality-Aware) ==========================
# class TAPPNet(nn.Module):
#     """
#     Adaptive Modality-Aware RONet V13 for DroneVehicle segmentation.

#     Architecture Overview:

#       Input [B, 4, H, W] (RGB + IR)
#         |
#         +-- Main4ChBackbone -> c2, c3, c4, c5
#         |
#         +-- EnhancedModalBranch(RGB) -> rgb_c2, rgb_c3, rgb_c4
#         +-- EnhancedModalBranch(IR)  -> ir_c2,  ir_c3,  ir_c4
#         |
#         +-- ModalityQualityAssessor(rgb_c3, ir_c3) -> alpha, beta, comp
#         |     (evaluates which modality is more informative)
#         |
#         +-- AdaptiveModalFusion(rgb_c2, ir_c2, alpha, beta, comp) -> fused_c2
#         +-- AdaptiveModalFusion(rgb_c3, ir_c3, alpha, beta, comp) -> fused_c3
#         |
#         +-- c2 = c2 + fused_c2  (modality-enhanced)
#         +-- c3 = c3 + fused_c3
#         |
#         +-- ViewAngleEncoder(c2, c3) -> handles drone angle/scale
#         +-- GSE_V2(c2, c3, c4, c5)   -> shape-aware enhancement
#         |
#         +-- QualityAwareAttDecoder x3  -> quality-conditioned skip fusion
#         |
#         +-- AdaptiveRefinementHead     -> small-target + boundary + deep supervision
#         |
#         Output [B, num_classes, H, W]

#     Key Innovation:
#       The network dynamically adapts to day/night and environmental conditions
#       by assessing modality information quality and routing features through
#       the most appropriate pathway. This is critical for DroneVehicle where:
#       - Night: IR features dominate (thermal vehicle signatures)
#       - Day: RGB features dominate (texture/color details)
#       - Mixed: complementary information from both modalities is fused
#     """
#     def __init__(
#         self,
#         num_classes=6,
#         use_enhanced_branches: bool = True,
#         use_quality_assessor: bool = True,
#         use_adaptive_fusion: bool = True,
#         use_gsep: bool = True,
#         use_quality_decoder: bool = True,
#     ):
#         super().__init__()
#         self.main_backbone = Main4ChBackbone()

#         # --- Enhanced Modal Branches (replaces V12's LightModalBranch) ---
#         self.use_enhanced_branches = use_enhanced_branches
#         if self.use_enhanced_branches:
#             self.rgb_branch = EMB(in_channels=3)
#             self.ir_branch = EMB(in_channels=1)

#         # # --- Modality Quality Assessor (NEW in V13) ---
#         # self.use_quality_assessor = use_quality_assessor
#         # if self.use_quality_assessor:
#         #     # Assess quality at c3 scale (128ch) - rich enough for quality evaluation
#         #     self.quality_assessor = ModalityQualityAssessor(128)

#         # --- Adaptive Modal Fusion (replaces V12's EnhancedModalGate) ---
#         self.use_adaptive_fusion = use_adaptive_fusion
#         if self.use_adaptive_fusion:
#             self.fusion_c2 = AMF(64)
#             self.fusion_c3 = AMF(128)

#         # --- GSE (from V12) ---
#         self.use_gsep = use_gsep
#         if self.use_gsep:
#             self.gsep_c2 = GSEP(64)
#             self.gsep_c3 = GSEP(128)
#             # self.gsep_c4 = GSEP(256)
#             # self.gsep_c5 = GSEP(512)
#             self.gsep_c4 = nn.Sigmoid()
#             self.gsep_c5 = nn.Sigmoid()

#         # --- Quality-Aware Decoder (enhanced from V12) ---
#         self.use_quality_decoder = use_quality_decoder
#         self.dec_c5 = QualityAwareAttDecoderBlock(512, 256, 256)
#         self.dec_c4 = QualityAwareAttDecoderBlock(256, 128, 128)
#         self.dec_c3 = QualityAwareAttDecoderBlock(128, 64, 64)

#         self.bu_refine = nn.Sequential(
#             ConvBNReLU(64, 64, 3, padding=1),
#             nn.Conv2d(64, 64, 3, padding=1),
#         )
#         self.coarse_head = nn.Sequential(
#             ConvBNReLU(64, 32, 3, padding=1),
#             nn.Conv2d(32, num_classes, 1),
#         )


#         self._init_weights()

#     def _init_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

#     def forward(self, fused, training=False):
#         """
#         Args:
#             fused:    [B, 4, H, W] (RGB 3ch + IR 1ch concatenated)
#             training: bool, enables deep supervision auxiliary output
#         Returns:
#             If training: (main_out, aux_out, quality_info_dict)
#             If not training: main_out
#         """
#         rgb = fused[:, 0:3, :, :]
#         ir = fused[:, 3:4, :, :]
#         input_size = fused.shape[2:]

#         # --- Main backbone ---
#         c2, c3, c4, c5 = self.main_backbone(fused)

#         # --- Enhanced modal branches ---
#         alpha, beta, comp = None, None, None
#         if self.use_enhanced_branches:
#             rgb_c2, rgb_c3, rgb_c4 = self.rgb_branch(rgb)
#             ir_c2, ir_c3, ir_c4 = self.ir_branch(ir)

#             # # --- Modality quality assessment ---
#             # if self.use_quality_assessor:
#             #     alpha, beta, comp = self.quality_assessor(rgb_c3, ir_c3)

#             # --- Adaptive fusion ---
#             if self.use_adaptive_fusion:
#                 if alpha is None:
#                     # Fallback: no quality assessment, use equal fusion
#                     alpha = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
#                     beta = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
#                     comp = torch.ones(c2.shape[0], 1, 1, 1, device=c2.device) * 0.5
#                 c2 = c2 + self.fusion_c2(rgb_c2, ir_c2, alpha, beta, comp)
#                 c3 = c3 + self.fusion_c3(rgb_c3, ir_c3, alpha, beta, comp)


#         # --- Shape-aware enhancement ---
#         if self.use_gsep:
#             c2 = self.gsep_c2(c2)
#             c3 = self.gsep_c3(c3)
#             c4 = self.gsep_c4(c4)
#             c5 = self.gsep_c5(c5)

#         # --- Quality-aware decoder ---
#         if self.use_quality_decoder and alpha is not None:
#             d5 = self.dec_c5(c5, c4, alpha, beta)
#             d4 = self.dec_c4(d5, c3, alpha, beta)
#             d3 = self.dec_c3(d4, c2, alpha, beta)
#         else:
#             d5 = self.dec_c5(c5, c4)
#             d4 = self.dec_c4(d5, c3)
#             d3 = self.dec_c3(d4, c2)

#         d3 = self.bu_refine(d3)
#         coarse_logits = self.coarse_head(d3)
#         main_out = F.interpolate(coarse_logits, scale_factor=4,
#                                   mode='bilinear', align_corners=False)
#         if training:
#             aux_out = F.interpolate(self.coarse_head(d3.detach()), scale_factor=4,
#                                      mode='bilinear', align_corners=False)
#             _one = fused.new_ones(fused.shape[0], 1, 1, 1)
#             quality_info = {
#                 'alpha': alpha if alpha is not None else _one * 0.5,
#                 'beta':  beta  if beta  is not None else _one * 0.5,
#                 'comp':  comp  if comp  is not None else _one * 0.5,
#             }
#             return main_out, aux_out, quality_info
#         else:
#             return main_out
    
# # ========================== Test ==========================
# if __name__ == "__main__":
#     model = TAPPNet(num_classes=2)
#     fused_input = torch.randn(2, 4, 512, 512)

#     # --- Inference test ---
#     model.eval()
#     with torch.no_grad():
#         output = model(fused_input, training=False)
#     print(f"[Inference] output shape: {output.shape}")

#     # --- Training test ---
#     model.train()
#     out_main, out_aux, quality = model(fused_input, training=True)
#     print("[Training] main shape: {} , aux shape: {}".format(out_main.shape,out_aux.shape))
#     print("[Training] alpha={:.3f}, beta={:.3f}, comp={:.3f}".format(quality["alpha"].mean().item(),quality["beta"].mean().item(),quality["comp"].mean().item()))
#     # --- Parameter count ---
#     total_params = sum(p.numel() for p in model.parameters())
#     trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     print(f"Total params: {total_params / 1e6:.2f}M")
#     print(f"Trainable params: {trainable_params / 1e6:.2f}M")
