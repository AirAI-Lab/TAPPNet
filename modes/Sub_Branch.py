# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from modes.GSE import GSE_V2_Physics as GSEP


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


# # ========================== 修复版 Enhanced Modal Branch ==========================
# class EnhancedModalBranch(nn.Module):
#     """
#     修复版单模态特征提取器
#     修复点：1. 移除浅层GSE  2. GSE残差衰减  3. 双分支幅值校准  4. 特征校准层
#     """
#     def __init__(self, in_channels, gse_res_scale: float = 0.5):
#         super().__init__()
#         self.in_channels = in_channels
#         self.gse_res_scale = gse_res_scale  # GSE残差衰减系数，控制幅值放大

#         # Stem：双分支幅值校准（IR单通道初始缩放，保证与RGB量级一致）
#         self.stem = nn.Sequential(
#             ConvBNReLU(in_channels, 32, 3, 2, 1),
#             ConvBNReLU(32, 32, 3, 1, 1),
#             ConvBNReLU(32, 64, 3, 1, 1),
#         )

#         self.maxpool = nn.MaxPool2d(3, 2, 1)
#         self.layer1 = _make_layer(BasicBlock, 64, 64, 2, 1)
#         self.layer2 = _make_layer(BasicBlock, 64, 128, 3, 2)
#         self.layer3 = _make_layer(BasicBlock, 128, 256, 2, 2)

#         # ========== 修复1：移除c2层GSE，仅保留深层c3、c4 ==========
#         # self.gsep_c2 = GSEP(64)  # 已移除，浅层噪声多，形状增强弊大于利
#         self.gsep_c3 = GSEP(128)
#         self.gsep_c4 = GSEP(256)

#         # ========== 修复2：GSE后增加1×1特征校准层，缓解形状特征过饱和 ==========
#         self.calib_c3 = nn.Sequential(
#             nn.Conv2d(128, 128, 1, bias=False),
#             nn.BatchNorm2d(128),
#             nn.ReLU6(inplace=True)
#         )
#         self.calib_c4 = nn.Sequential(
#             nn.Conv2d(256, 256, 1, bias=False),
#             nn.BatchNorm2d(256),
#             nn.ReLU6(inplace=True)
#         )

#         # ========== 修复3：IR分支初始幅值校准 ==========
#         # 若为单通道IR输入，增加初始缩放系数，保证与3通道RGB初始量级接近
#         if in_channels == 1:
#             self.input_scale = nn.Parameter(torch.tensor(1.732))  # sqrt(3)，匹配3通道均值
#         else:
#             self.input_scale = None

#     def forward(self, x):
#         # 输入幅值校准
#         if self.input_scale is not None:
#             x = x * self.input_scale

#         c1 = self.stem(x)
#         c2 = self.maxpool(c1)
#         c2 = self.layer1(c2)
#         # c2 不再经过GSE，保留原始语义特征，减少背景噪声放大

#         c3 = self.layer2(c2)
#         # ========== 修复4：GSE残差衰减 + 特征校准 ==========
#         c3_gse = self.gsep_c3(c3)
#         c3 = c3 + c3_gse * self.gse_res_scale  # 残差衰减，避免双重残差放大
#         c3 = self.calib_c3(c3)

#         c4 = self.layer3(c3)
#         c4_gse = self.gsep_c4(c4)
#         c4 = c4 + c4_gse * self.gse_res_scale
#         c4 = self.calib_c4(c4)

#         return c2, c3, c4








# Sub_Branch的V1版本
import torch.nn as nn
import torch.nn.functional as F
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
        # self.gsep_c2 = GSEP(64)
        self.gsep_c3 = GSEP(128)
        # self.gsep_c4 = GSEP(256)

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.maxpool(c1)
        c2 = self.layer1(c2)
        # c2 = self.gsep_c2(c2)
        c3 = self.layer2(c2)
        c3 = self.gsep_c3(c3)
        c4 = self.layer3(c3)
        # c4 = self.gsep_c4(c4)
        return c2, c3, c4