import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# 1. 基础卷积模块
# ============================================================================
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1):
        super().__init__()
        if kernel_size > 1 and groups == 1:
            # 深度可分离卷积（轻量化核心）
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, 
                         dilation=dilation, groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU6(inplace=True),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
            )
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, 
                                 dilation=dilation, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


# ============================================================================
# 2. 【定制化终极版】MultiDilationConv
# ✅ 核心修正：Padding=Dilation，保证所有分支尺寸完全一致
# 功能：dilation=0~K → 等权重融合 → 归一化激活
# ============================================================================
class MultiDilationConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, K=2):
        """
        :param K: 最大空洞圈数，分支数 = K+1
        自动匹配 padding = dilation，保证所有分支输出尺寸 = 输入尺寸
        """
        super().__init__()
        self.K = K
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 构建 K+1 个分支：dilation = 0,1,...,K | padding = dilation
        self.dilation_branches = nn.ModuleList()
        for d in range(0, K + 1):
            # 深度可分离空洞卷积 + 自动尺寸对齐
            branch = nn.Sequential(
                # 深度卷积：padding=d → 尺寸严格对齐
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=d,  # 核心修正：padding = 当前空洞率
                    dilation=d,
                    groups=in_channels,
                    bias=False
                ),
                nn.BatchNorm2d(in_channels),
                nn.ReLU6(inplace=True),
                # 逐点卷积：通道变换
                nn.Conv2d(in_channels, out_channels, 1, bias=False)
            )
            self.dilation_branches.append(branch)

        # 融合后归一化
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        # 1. 所有分支前向（尺寸完全一致）
        outputs = [branch(x) for branch in self.dilation_branches]
        # 2. 等权重加权合并
        fused = sum(outputs) / len(outputs)
        # 3. 归一化+激活
        return self.relu(self.bn(fused))


# ============================================================================
# 3. 核心增强模块
# ============================================================================
class MultiScaleASPP(nn.Module):
    """最终层多尺度融合"""
    def __init__(self, in_channels, out_channels, atrous_rates=[3, 6, 9]):
        super().__init__()
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvBNReLU(in_channels, out_channels, kernel_size=1, padding=0)
        )
        
        self.aspp_modules = nn.ModuleList([
            ConvBNReLU(in_channels, out_channels, kernel_size=1, padding=0)
        ])
        
        for rate in atrous_rates:
            self.aspp_modules.append(
                ConvBNReLU(in_channels, out_channels, kernel_size=3, 
                          padding=rate, dilation=rate)
            )
        
        self.fuse = nn.Sequential(
            ConvBNReLU(out_channels * (len(atrous_rates) + 2), out_channels, kernel_size=1),
            nn.Dropout2d(0.1)
        )

    def forward(self, x):
        pool = self.image_pool(x)
        pool = F.interpolate(pool, size=x.shape[2:], mode='bilinear', align_corners=False)
        aspp_outs = [pool] + [module(x) for module in self.aspp_modules]
        aspp_concat = torch.cat(aspp_outs, dim=1)
        return self.fuse(aspp_concat)


class RectangularFeatureExtractor(nn.Module):
    """车辆矩形结构感知（核心保留）"""
    def __init__(self, in_channels, out_channels, k=5):
        super().__init__()
        pad = k // 2
        self.h_branch = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(1, k), padding=(0, pad), groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.v_branch = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=(k, 1), padding=(pad, 0), groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.square_branch = ConvBNReLU(in_channels, out_channels, kernel_size=3)

        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x):
        h_feat = self.h_branch(x)
        v_feat = self.v_branch(x)
        s_feat = self.square_branch(x)
        fused = torch.cat([h_feat, v_feat, s_feat], dim=1)
        return self.fuse(fused)


class ECALayer(nn.Module):
    """轻量化通道注意力"""
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class ModalityGate(nn.Module):
    """RGB+IR模态门控融合"""
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x)


# ====================== 【保留】EdgeDilation（内置定制尺寸对齐卷积）======================
class AggressiveEdgeDilation(nn.Module):
    def __init__(self, in_channels, kernel_size=3, dilation_strength=0.5, K=2):
        super().__init__()
        self.dilation_strength = dilation_strength
        # 定制化多空洞卷积（尺寸完全对齐）
        self.dilation_conv = MultiDilationConv(in_channels, in_channels, kernel_size, K=K)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, x):
        dilated_feat = self.dilation_conv(x)
        residual = self.dilation_strength * self.activation(dilated_feat)
        return x + residual


# ====================== 【仅低层】TextureReward ======================
class TextureReward(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        local_mean = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        texture = torch.abs(x - local_mean)
        weight = self.sigmoid(self.proj(texture))
        return x * (1.0 + weight)


# ============================================================================
# 4. 4通道共享骨干网络（RGB+IR）
# ============================================================================
class EnhancedMobileNetV3Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBNReLU(4, 16, stride=2),
            ConvBNReLU(16, 24, stride=2),
            ConvBNReLU(24, 24, stride=1),
            ConvBNReLU(24, 48, stride=2),
            ConvBNReLU(48, 48, stride=1),
            ConvBNReLU(48, 96, stride=2),
            ConvBNReLU(96, 96, stride=1),
        )

    def forward(self, x):
        c1 = self.features[0](x)
        c2 = self.features[2](self.features[1](c1))
        c3 = self.features[4](self.features[3](c2))
        c4 = self.features[6](self.features[5](c3))
        return c1, c2, c3, c4


# ============================================================================
# 5. 最终分割网络（全要求满足）
# ============================================================================
class RecallOrientedSegmentor(nn.Module):
    def __init__(
        self,
        num_classes=6,
        use_edge_dilation=True,
        inference_threshold=0.1
    ):
        super().__init__()
        self.num_classes = num_classes
        self.inference_threshold = inference_threshold
        self.use_edge_dilation = use_edge_dilation
        
        # 骨干网络
        self.backbone = EnhancedMobileNetV3Backbone()
        
        # 模态门控
        self.mod_gate1 = ModalityGate(16)
        self.mod_gate2 = ModalityGate(24)
        self.mod_gate3 = ModalityGate(48)
        self.mod_gate4 = ModalityGate(96)
        
        # 仅低层纹理增强
        self.texture_reward1 = TextureReward(16)
        self.texture_reward2 = TextureReward(24)
        
        # 矩形结构提取
        self.rect_extractor1 = RectangularFeatureExtractor(16, 16, k=5)
        self.rect_extractor2 = RectangularFeatureExtractor(24, 24, k=5)
        self.rect_extractor3 = RectangularFeatureExtractor(48, 48, k=7)
        self.rect_extractor4 = RectangularFeatureExtractor(96, 96, k=7)
        
        # 解码器
        self.decode4 = nn.Sequential(ConvBNReLU(192, 160), ECALayer(160), ConvBNReLU(160, 96, 1))
        self.decode3 = nn.Sequential(ConvBNReLU(192, 160), ECALayer(160), ConvBNReLU(160, 64, 1))
        self.decode2 = nn.Sequential(ConvBNReLU(112, 128), ECALayer(128), ConvBNReLU(128, 64, 1))
        self.decode1 = nn.Sequential(ConvBNReLU(96, 128), ECALayer(128), ConvBNReLU(128, 64, 1))
        
        # 多尺度融合
        self.final_aspp = MultiScaleASPP(64, 64)

        # 边缘增强（定制卷积）
        self.edge_dilation = AggressiveEdgeDilation(in_channels=64, K=2)
        
        # 分割头
        self.boundary_head = nn.Sequential(ConvBNReLU(64, 32), nn.Conv2d(32, 1, 1))
        self.seg_head = nn.Sequential(ConvBNReLU(64, 64), nn.Conv2d(64, num_classes, 1))

    def forward(self, x, return_boundary=False):
        N, C, H, W = x.shape
        if C != 4:
            raise ValueError("输入必须为4通道：RGB(3) + IR(1)")

        # 特征提取
        c1, c2, c3, c4 = self.backbone(x)
        
        # 模态融合
        c1 = self.mod_gate1(c1)
        c2 = self.mod_gate2(c2)
        c3 = self.mod_gate3(c3)
        c4 = self.mod_gate4(c4)
        
        # 低层纹理增强
        c1 = self.texture_reward1(c1)
        c2 = self.texture_reward2(c2)
        
        # 矩形结构增强
        c1_fine = self.rect_extractor1(c1)
        c2_fine = self.rect_extractor2(c2)
        c3_fine = self.rect_extractor3(c3)
        c4_fine = self.rect_extractor4(c4)
        
        # 解码上采样
        d4 = self.decode4(torch.cat([c4, c4_fine], dim=1))
        d3 = self.decode3(torch.cat([c3, c3_fine, F.interpolate(d4, c3.shape[2:], mode='bilinear', align_corners=False)], dim=1))
        d2 = self.decode2(torch.cat([c2, c2_fine, F.interpolate(d3, c2.shape[2:], mode='bilinear', align_corners=False)], dim=1))
        d1 = self.decode1(torch.cat([c1, c1_fine, F.interpolate(d2, c1.shape[2:], mode='bilinear', align_corners=False)], dim=1))
        
        # 边缘增强
        if self.use_edge_dilation:
            d1 = self.edge_dilation(d1)

        # 输出
        feat = self.final_aspp(d1)
        boundary_logits = F.interpolate(self.boundary_head(d1), (H,W), mode='bilinear', align_corners=False)
        seg_logits = F.interpolate(self.seg_head(feat), (H,W), mode='bilinear', align_corners=False)
        
        # 训练/推理
        if self.training or return_boundary:
            return seg_logits, boundary_logits
        
        probs = F.softmax(seg_logits, dim=1)
        max_prob, pred = torch.max(probs, dim=1)
        pred[max_prob < self.inference_threshold] = 0
        return pred


# ============================================================================
# 测试代码
# ============================================================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = RecallOrientedSegmentor(num_classes=6).to(device)
    model.eval()
    
    # 4通道输入
    x = torch.randn(2, 4, 640, 512).to(device)
    
    with torch.no_grad():
        seg_logits, boundary_logits = model(x, return_boundary=True)
        pred_mask = model(x)
        
        print(f"分割输出形状: {seg_logits.shape}")
        print(f"边界输出形状: {boundary_logits.shape}")
        print(f"推理掩码形状: {pred_mask.shape}")
    
    # 参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n总参数量: {total_params / 1e6:.2f}M")