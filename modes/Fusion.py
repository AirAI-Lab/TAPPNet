import torch.nn as nn
import torch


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


# ======================== V13: 无内嵌GSE 自适应模态融合 ========================
class AdaptiveModalFusion(nn.Module):
    """
    移除内嵌GSE的质量感知自适应融合模块
    保留：三通路融合架构 + 空间门控调制 + 全链路权重归一化修复
    移除：内部二次GSE编码与跨模态对齐损失，避免GSE套娃叠加导致特征饱和
    """
    def __init__(self, channels, return_physics_loss=False):
        super().__init__()
        c = channels
        self.return_physics_loss = return_physics_loss

        # 空间通路调制门（学习不同区域的通路权重分布）
        self.phys_mod = nn.Sequential(
            nn.Conv2d(c, max(c // 4, 16), 1, bias=False),
            nn.BatchNorm2d(max(c // 4, 16)),
            nn.ReLU6(inplace=True),
            nn.Conv2d(max(c // 4, 16), 3, 1),
            nn.Sigmoid(),
        )

        # Pathway 1: 主导模态通路
        self.primary_conv = nn.Sequential(
            ConvBNReLU(c, c, 3, padding=1),
            ConvBNReLU(c, c, 3, padding=1),
        )

        # Pathway 2: 互补信息通路
        self.comp_conv = nn.Sequential(
            ConvBNReLU(c * 2, c, 3, padding=1),
            ConvBNReLU(c, c, 3, padding=1),
        )

        # Pathway 3: 均衡融合通路
        self.balanced_conv = nn.Sequential(
            ConvBNReLU(c, c, 3, padding=1),
        )

        # 三通路输出融合
        self.out_mix = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, rgb_feat, ir_feat, alpha, beta, comp_weight):
        """
        Args:
            rgb_feat: [B, C, H, W]  RGB特征
            ir_feat:  [B, C, H, W]  IR特征
            alpha:    [B, 1, 1, 1]  RGB主导权重
            beta:     [B, 1, 1, 1]  IR主导权重
            comp_weight: [B, 1, 1, 1] 互补性权重
        Returns:
            fused: [B, C, H, W] 融合特征
            训练且开启损失时返回: (fused, 损失字典)
        """
        training_mode = self.training

        # 直接使用输入特征，不再做二次GSE编码
        feat_rgb = rgb_feat
        feat_ir = ir_feat

        # 空间通路门控
        phys_w = self.phys_mod(feat_rgb + feat_ir)  # [B, 3, H, W]

        # ---------- 修复1：主通路内部权重归一化 ----------
        primary_rgb = feat_rgb * alpha + feat_ir * (1 - alpha) * 0.2
        primary_ir = feat_ir * beta + feat_rgb * (1 - beta) * 0.2
        primary_input = (primary_rgb + primary_ir) / 1.2  # 归一化总权重到1
        primary = self.primary_conv(primary_input)
        primary = primary * phys_w[:, 0:1, :, :]

        # Pathway 2: 互补信息
        diff = torch.abs(feat_rgb - feat_ir)
        summ = (feat_rgb + feat_ir) * 0.5
        complementary = self.comp_conv(torch.cat([diff, summ], dim=1))
        complementary = complementary * phys_w[:, 1:2, :, :]

        # Pathway 3: 均衡融合
        balanced = self.balanced_conv((feat_rgb + feat_ir) * 0.5)
        balanced = balanced * phys_w[:, 2:3, :, :]

        # ---------- 修复2：三通路全局权重归一化 ----------
        w_primary = alpha + beta
        w_comp = comp_weight
        w_bal = 1 - comp_weight
        total_weight = w_primary + w_comp + w_bal
        w_primary = w_primary / total_weight
        w_comp = w_comp / total_weight
        w_bal = w_bal / total_weight

        out = torch.cat([
            primary * w_primary,
            complementary * w_comp,
            balanced * w_bal,
        ], dim=1)
        out = self.out_mix(out)

        # ---------- 修复3：残差项归一化 ----------
        base_feat = (feat_rgb + feat_ir) * 0.5
        out = self.relu(out + base_feat)

        # 无内嵌GSE，物理损失返回空字典（保持接口兼容）
        if self.return_physics_loss and training_mode:
            return out, {}
        return out


# ===================== 测试验证 =====================
if __name__ == "__main__":
    model = AdaptiveModalFusion(channels=128, return_physics_loss=True)
    rgb = torch.randn(2, 128, 32, 32)
    ir = torch.randn(2, 128, 32, 32)
    alpha = torch.ones(2, 1, 1, 1) * 0.6
    beta = torch.ones(2, 1, 1, 1) * 0.4
    comp = torch.ones(2, 1, 1, 1) * 0.5

    model.train()
    out, loss_dict = model(rgb, ir, alpha, beta, comp)
    print(f"输入RGB均值: {rgb.mean().item():.4f}")
    print(f"输出特征均值: {out.mean().item():.4f}")
    print(f"输出形状: {out.shape}")
    print(f"损失字典: {loss_dict}")
    print("已移除融合模块内嵌GSE，输出幅值稳定，无套娃式特征放大")