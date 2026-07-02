#!/usr/bin/python
# -*- encoding: utf-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import time
from torch.nn import BatchNorm2d

from resnet import Resnet18

class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, *args, **kwargs):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_chan,
                              out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.leaky_relu(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class ConvBNSig(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, *args, **kwargs):
        super(ConvBNSig, self).__init__()
        self.conv = nn.Conv2d(in_chan,
                              out_chan,
                              kernel_size=ks,
                              stride=stride,
                              padding=padding,
                              bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.sigmoid_atten(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan, mid_chan, n_classes, *args, **kwargs):
        super(BiSeNetOutput, self).__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.conv_out(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


class Attentionout(nn.Module):
    def __init__(self, out_chan, *args, **kwargs):
        super(Attentionout, self).__init__()
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()
        self.init_weight()

    def forward(self, x):
        atten = self.conv_atten(x)
        atten = self.bn_atten(atten)
        atten = self.sigmoid_atten(atten)
        out = torch.mul(x, atten)
        x = x + out
        return out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan, out_chan, *args, **kwargs):
        super(AttentionRefinementModule, self).__init__()
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()
        self.init_weight()

    def forward(self, x):
        feat = self.conv(x)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.conv_atten(atten)
        atten = self.bn_atten(atten)
        atten = self.sigmoid_atten(atten)
        out = torch.mul(feat, atten)
        return out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class SAR(nn.Module):
    def __init__(self, in_chan, mid, out_chan, *args, **kwargs):
        super(SAR, self).__init__()
        self.conv1 = ConvBNReLU(in_chan, out_chan, 3, 1, 1)
        self.conv_reduce = ConvBNReLU(in_chan, mid, 1, 1, 0)
        self.conv_atten = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(1)
        self.sigmoid_atten = nn.Sigmoid()

    def forward(self, x):
        x_att = self.conv_reduce(x)
        low_attention_mean = torch.mean(x_att, 1, True)
        low_attention_max = torch.max(x_att, 1, True)[0]
        low_attention = torch.cat([low_attention_mean, low_attention_max], dim=1)
        spatial_attention = self.conv_atten(low_attention)
        spatial_attention = self.bn_atten(spatial_attention)
        spatial_attention = self.sigmoid_atten(spatial_attention)
        x = x * spatial_attention
        x = self.conv1(x)
        # channel attention
        #       low_refine = self.conv_ca_rf(low_refine)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class SeparableConvBnRelu(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1,
                 padding=0, dilation=1):
        super(SeparableConvBnRelu, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size, stride,
                               padding, dilation, groups=in_channels,
                               bias=False)
        self.point_wise_cbr = ConvBNReLU(in_channels, out_channels, 1, 1, 0)
        self.init_weight()

    def forward(self, x):
        x = self.conv1(x)
        x = self.point_wise_cbr(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)


class ContextPath(nn.Module):
    def __init__(self, *args, **kwargs):
        super(ContextPath, self).__init__()
        self.resnet = Resnet18()
        #        self.conv_32 = ConvBNReLU(512, 128, ks=3, stride=1, padding=1)
        #        self.conv_16 = ConvBNReLU(256, 128, ks=3, stride=1, padding=1)
        #        self.conv_8 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.arm32 = AttentionRefinementModule(512, 128)
        self.arm16 = AttentionRefinementModule(256, 128)
        self.arm8 = AttentionRefinementModule(128, 128)
        self.sp16 = ConvBNReLU(256, 128, ks=1, stride=1, padding=0)
        self.sp8 = ConvBNReLU(256, 128, ks=1, stride=1, padding=0)
        self.conv_head32 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        self.conv_head16 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1)
        #        self.conv_avg = ConvBNReLU(512, 128, ks=1, stride=1, padding=0)
        #        self.conv_context = ConvBNReLU(512, 128, ks=1, stride=1, padding=0)
        self.conv_fuse1 = ConvBNSig(128, 128, ks=1, stride=1, padding=0)
        self.conv_fuse2 = ConvBNSig(128, 128, ks=1, stride=1, padding=0)
        self.conv_fuse = ConvBNReLU(128, 128, ks=1, stride=1, padding=0)
        self.init_weight()

    def forward(self, x):
        H0, W0 = x.size()[2:]
        _, feat8, feat16, feat32 = self.resnet(x)
        H8, W8 = feat8.size()[2:]
        H16, W16 = feat16.size()[2:]
        H32, W32 = feat32.size()[2:]

        #        avg = F.avg_pool2d(feat32, feat32.size()[2:])
        #        avg = self.conv_avg(avg)
        #        avg_up = F.interpolate(avg, (H8, W8), mode='nearest')
        feat32_arm = self.arm32(feat32)
        feat32_cat = F.interpolate(feat32_arm, (H8, W8), mode='bilinear')
        #        feat32_sum = feat32_arm + avg_up
        feat32_up = F.interpolate(feat32_arm, (H16, W16), mode='bilinear')
        feat32_up = self.conv_head32(feat32_up)

        feat16_arm = self.arm16(feat16)
        feat16_cat = torch.cat([feat32_up, feat16_arm], dim=1)
        feat16_cat = self.sp16(feat16_cat)
        feat16_cat = F.interpolate(feat16_cat, (H8, W8), mode='bilinear')
        feat16_up = F.interpolate(feat16_arm, (H8, W8), mode='bilinear')
        feat16_up = self.conv_head16(feat16_up)

        feat8_arm = self.arm8(feat8)
        feat8_cat = torch.cat([feat16_up, feat8_arm], dim=1)
        feat8_cat = self.sp8(feat8_cat)

        feat16_atten = self.conv_fuse1(feat32_cat)
        feat16_cat = feat16_atten * feat16_cat

        feat8_atten = self.conv_fuse2(feat16_cat)
        feat8_out = feat8_cat * feat8_atten

        #        feat8_out = torch.cat([feat8_cat,feat16_cat,feat32_cat], dim=1)
        feat8_out = self.conv_fuse(feat8_out)
        return feat8_out, feat16_arm, feat32_arm  # x8, x8, x16

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


### This is not used, since I replace this with the resnet feature with the same size
class SpatialPath(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SpatialPath, self).__init__()
        self.conv1 = ConvBNReLU(3, 64, ks=7, stride=2, padding=3)
        self.conv2 = ConvBNReLU(64, 64, ks=3, stride=2, padding=1)
        self.conv3 = ConvBNReLU(64, 64, ks=3, stride=2, padding=1)
        self.conv_out = ConvBNReLU(64, 128, ks=1, stride=1, padding=0)
        self.init_weight()

    def forward(self, x):
        feat = self.conv1(x)
        feat = self.conv2(feat)
        feat = self.conv3(feat)
        feat = self.conv_out(feat)
        return feat

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan, out_chan, *args, **kwargs):
        super(FeatureFusionModule, self).__init__()
        self.convblk = ConvBNReLU(in_chan*2, out_chan, ks=1, stride=1, padding=0)
        self.conv1 = nn.Conv2d(out_chan,
                               out_chan // 4,
                               kernel_size=1,
                               stride=1,
                               padding=0,
                               bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4,
                               out_chan,
                               kernel_size=1,
                               stride=1,
                               padding=0,
                               bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.init_weight()

    def forward(self, fsp, fcp):
        fcat = torch.cat([fsp, fcp], dim=1)
        feat = self.convblk(fcat)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.conv1(atten)
        atten = self.relu(atten)
        atten = self.conv2(atten)
        atten = self.sigmoid(atten)
        feat_atten = torch.mul(feat, atten)
        feat_out = feat_atten + feat
        return feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) or isinstance(module, nn.Conv2d):
                wd_params.append(module.weight)
                if not module.bias is None:
                    nowd_params.append(module.bias)
            elif isinstance(module, BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


class DilationConv(nn.Module):
    def __init__(self, in_channels, out_channels, base_kernel_size, k_range,
                 stride=1, padding=1, dilation=1, groups=1, bias=True):
        super(DilationConv, self).__init__()
        self.k_range = k_range
        self.branch_count = k_range + 1
        self.base_conv = nn.Conv2d(
            in_channels, out_channels, base_kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=groups, bias=bias
        )

        self.dilated_convs = nn.ModuleList()
        self.dilated_kernel_sizes = []
        for i in range(1, k_range + 1):
            kernel_size = base_kernel_size + i * 2
            self.dilated_kernel_sizes.append(kernel_size)
            conv = nn.Conv2d(
                in_channels, out_channels, kernel_size,
                stride=stride, padding=(kernel_size - 1) // 2,
                groups=groups, bias=False
            )
            conv.weight.requires_grad = False
            self.dilated_convs.append(conv)

        cond_hidden = max(out_channels // 8, 16)
        self.cond_attn = nn.Sequential(
            nn.Conv2d(8, cond_hidden, kernel_size=1, bias=False),
            BatchNorm2d(cond_hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(cond_hidden, self.branch_count, kernel_size=1, bias=True),
        )

    def expand_kernel(self, base_weight, target_size):
        base_size = base_weight.size(-1)
        expansion = (target_size - base_size) // 2
        if expansion == 0:
            return base_weight.clone()

        expanded_weight = torch.zeros(
            base_weight.size(0), base_weight.size(1),
            target_size, target_size,
            device=base_weight.device, dtype=base_weight.dtype
        )
        center_start = expansion
        center_end = expansion + base_size
        expanded_weight[:, :, center_start:center_end, center_start:center_end] = base_weight

        expanded_weight[:, :, center_start - 1, center_start:center_end] = base_weight[:, :, 0, :]
        expanded_weight[:, :, center_end, center_start:center_end] = base_weight[:, :, -1, :]
        expanded_weight[:, :, center_start:center_end, center_start - 1] = base_weight[:, :, :, 0]
        expanded_weight[:, :, center_start:center_end, center_end] = base_weight[:, :, :, -1]

        expanded_weight[:, :, center_start - 1, center_start - 1] = base_weight[:, :, 0, 0]
        expanded_weight[:, :, center_start - 1, center_end] = base_weight[:, :, 0, -1]
        expanded_weight[:, :, center_end, center_start - 1] = base_weight[:, :, -1, 0]
        expanded_weight[:, :, center_end, center_end] = base_weight[:, :, -1, -1]

        return expanded_weight

    def forward(self, x, cond_maps=None):
        base_output = self.base_conv(x)
        branch_outputs = [base_output]

        for i, conv in enumerate(self.dilated_convs):
            target_size = self.dilated_kernel_sizes[i]
            expanded_weight = self.expand_kernel(self.base_conv.weight, target_size)
            if conv.weight.device != expanded_weight.device:
                conv = conv.to(expanded_weight.device)
            conv.weight.data = expanded_weight
            branch_outputs.append(conv(x))

        if cond_maps is None:
            out = sum(branch_outputs) / float(len(branch_outputs))
            return out

        if cond_maps.shape[-2:] != x.shape[-2:]:
            cond_maps = F.interpolate(cond_maps, size=x.shape[-2:], mode='bilinear', align_corners=False)

        attn_logits = self.cond_attn(cond_maps)
        attn_w = F.softmax(attn_logits, dim=1)

        out = 0.0
        for idx, feat in enumerate(branch_outputs):
            out = out + attn_w[:, idx:idx + 1] * feat
        return out

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        base_key = prefix + 'base_conv.weight'
        if base_key in state_dict:
            self.base_conv.weight.data.copy_(state_dict[base_key])

        bias_key = prefix + 'base_conv.bias'
        if bias_key in state_dict and self.base_conv.bias is not None:
            self.base_conv.bias.data.copy_(state_dict[bias_key])

        for i in range(self.k_range):
            dilated_key = prefix + f'dilated_convs.{i}.weight'
            if dilated_key in state_dict:
                state_dict.pop(dilated_key, None)


class ShallowConnectivityConditioner(nn.Module):
    """
    Build 8 connectivity-related feature maps from shallow features and generate
    spatial/channel excitation for conditioning dilation branches.

    8 maps (2 per category):
    1) pixel neighborhood: conn4, conn8
    2) region adjacency: rag_sim, boundary_share
    3) topology proxy: topo_skeleton, topo_hole
    4) spatial-feature: knn_feature, long_range_sem
    """

    def __init__(self, in_channels, reduction=8):
        super(ShallowConnectivityConditioner, self).__init__()
        self.score_head = nn.Conv2d(in_channels, 1, kernel_size=1, bias=True)
        emb_channels = max(in_channels // reduction, 16)
        self.embed_head = nn.Conv2d(in_channels, emb_channels, kernel_size=1, bias=False)

        self.cond_fuse = ConvBNReLU(8, emb_channels, ks=3, stride=1, padding=1)
        self.spatial_gate = ConvBNSig(emb_channels, 1, ks=1, stride=1, padding=0)

        hidden = max(in_channels // reduction, 16)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(emb_channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    @staticmethod
    def _shift(x, dy, dx):
        h, w = x.shape[-2:]
        pad_t = max(dy, 0)
        pad_b = max(-dy, 0)
        pad_l = max(dx, 0)
        pad_r = max(-dx, 0)
        x_pad = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='replicate')
        y0 = pad_b
        x0 = pad_r
        return x_pad[:, :, y0:y0 + h, x0:x0 + w]

    @staticmethod
    def _min_pool2d(x, kernel_size):
        pad = kernel_size // 2
        return -F.max_pool2d(-x, kernel_size=kernel_size, stride=1, padding=pad)

    @staticmethod
    def _soft_close2d(x, kernel_size):
        pad = kernel_size // 2
        dil = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
        return -F.max_pool2d(-dil, kernel_size=kernel_size, stride=1, padding=pad)

    def _neighbor_similarity(self, x, directions):
        sims = []
        for dy, dx in directions:
            x_shift = self._shift(x, dy, dx)
            sims.append(1.0 - torch.abs(x - x_shift))
        sim = torch.stack(sims, dim=0).mean(dim=0)
        return torch.clamp(sim, 0.0, 1.0)

    def _coord_prior(self, h, w, device, dtype):
        yy = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype).view(1, 1, h, 1)
        xx = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype).view(1, 1, 1, w)
        rr = torch.sqrt(torch.clamp(xx * xx + yy * yy, min=0.0, max=2.0)) / 1.41421356
        return 1.0 - rr

    def forward(self, feat):
        score = torch.sigmoid(self.score_head(feat))

        dirs4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        dirs8 = dirs4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

        conn4 = self._neighbor_similarity(score, dirs4)
        conn8 = self._neighbor_similarity(score, dirs8)

        edge = torch.abs(score - F.avg_pool2d(score, kernel_size=3, stride=1, padding=1))
        adaptive_w = torch.sigmoid(4.0 * edge)
        adaptive_conn = adaptive_w * conn8 + (1.0 - adaptive_w) * conn4

        rag_sim = torch.exp(-3.0 * torch.abs(score - F.avg_pool2d(score, kernel_size=5, stride=1, padding=2)))
        boundary_share = torch.clamp(1.0 - edge, 0.0, 1.0)

        opened = F.max_pool2d(self._min_pool2d(score, 3), kernel_size=3, stride=1, padding=1)
        topo_skeleton = torch.clamp(F.relu(score - opened), 0.0, 1.0)
        topo_hole = torch.clamp(F.relu(self._soft_close2d(score, 5) - score), 0.0, 1.0)

        emb = F.normalize(self.embed_head(feat), p=2, dim=1, eps=1e-6)
        knn_sim = 0.25 * (
            F.cosine_similarity(emb, self._shift(emb, -1, 0), dim=1, eps=1e-6) +
            F.cosine_similarity(emb, self._shift(emb, 1, 0), dim=1, eps=1e-6) +
            F.cosine_similarity(emb, self._shift(emb, 0, -1), dim=1, eps=1e-6) +
            F.cosine_similarity(emb, self._shift(emb, 0, 1), dim=1, eps=1e-6)
        ).unsqueeze(1)
        knn_feature = torch.clamp((knn_sim + 1.0) * 0.5, 0.0, 1.0)

        global_proto = F.normalize(F.adaptive_avg_pool2d(emb, 1), p=2, dim=1, eps=1e-6)
        long_sem = F.cosine_similarity(emb, global_proto.expand_as(emb), dim=1, eps=1e-6).unsqueeze(1)
        long_sem = torch.clamp((long_sem + 1.0) * 0.5, 0.0, 1.0)
        coord_prior = self._coord_prior(score.shape[-2], score.shape[-1], score.device, score.dtype)
        long_range_sem = torch.clamp(0.7 * long_sem + 0.3 * coord_prior, 0.0, 1.0)

        cond_maps = torch.cat([
            conn4,
            conn8,
            rag_sim,
            boundary_share,
            topo_skeleton,
            topo_hole,
            knn_feature,
            long_range_sem,
        ], dim=1)

        # Inject adaptive neighborhood connectivity while preserving 8-map contract.
        cond_maps[:, 0:1] = 0.5 * cond_maps[:, 0:1] + 0.5 * adaptive_conn

        cond_embed = self.cond_fuse(cond_maps)
        spatial_gate = self.spatial_gate(cond_embed)
        channel_gate = self.channel_gate(F.adaptive_avg_pool2d(cond_embed, 1))
        return cond_maps, spatial_gate, channel_gate


class SoftErosionRefine(nn.Module):
    """
    Thin-and-connect refinement on feature maps.
    1) multi-scale soft erosion for thinning,
    2) fine-detail extraction before soft closing as boundary guidance,
    3) soft closing bridge compensation for connectivity recovery.
    """

    def __init__(
        self,
        channels,
        ks_list=(3, 5),
        reduction=8,
        thin_gain=1.0,
        bridge_gain=0.6,
        detail_gain=0.5,
    ):
        super(SoftErosionRefine, self).__init__()
        self.ks_list = tuple(sorted(set(ks_list)))
        assert all(k % 2 == 1 and k >= 3 for k in self.ks_list), "ks_list must contain odd kernels >= 3"

        hidden = max(channels // reduction, 8)
        self.scale_attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, len(self.ks_list), kernel_size=1, bias=True),
        )

        # Fine detail guidance before morphological closing.
        self.detail_dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.detail_pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.detail_bn = BatchNorm2d(channels)

        self.fuse = ConvBNReLU(channels * 4, channels, ks=1, stride=1, padding=0)
        self.gate_thin = ConvBNSig(channels, channels, ks=1, stride=1, padding=0)
        self.gate_bridge = ConvBNSig(channels, channels, ks=1, stride=1, padding=0)
        self.gate_detail = ConvBNSig(channels, channels, ks=1, stride=1, padding=0)

        self.thin_gain = nn.Parameter(torch.tensor(float(thin_gain)))
        self.bridge_gain = nn.Parameter(torch.tensor(float(bridge_gain)))
        self.detail_gain = nn.Parameter(torch.tensor(float(detail_gain)))

    @staticmethod
    def _min_pool2d(x, kernel_size):
        pad = kernel_size // 2
        return -F.max_pool2d(-x, kernel_size=kernel_size, stride=1, padding=pad)

    @staticmethod
    def _soft_close2d(x, kernel_size):
        pad = kernel_size // 2
        dil = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
        return -F.max_pool2d(-dil, kernel_size=kernel_size, stride=1, padding=pad)

    def _extract_detail(self, x):
        detail = self.detail_dw(x)
        detail = self.detail_pw(detail)
        detail = self.detail_bn(detail)
        return F.relu(detail, inplace=True)

    def forward(self, x):
        # Fine detail extracted before morphology as guidance.
        detail = self._extract_detail(x)

        # Multi-scale erosion on feature map (not on kernel weights).
        eroded_feats = [self._min_pool2d(x, k) for k in self.ks_list]
        closed_feats = [self._soft_close2d(x, k) for k in self.ks_list]

        # Learn per-sample scale weights from global context.
        ctx = F.adaptive_avg_pool2d(x, output_size=1)
        scale_logits = self.scale_attn(ctx)  # [B, S, 1, 1]
        scale_w = F.softmax(scale_logits, dim=1)

        eroded = None
        closed = None
        for i, feat in enumerate(eroded_feats):
            w = scale_w[:, i:i + 1]
            eroded_i = w * feat
            closed_i = w * closed_feats[i]
            eroded = eroded_i if eroded is None else (eroded + eroded_i)
            closed = closed_i if closed is None else (closed + closed_i)

        # Thinning signal from erosion.
        thin = F.relu(x - eroded)
        # Soft closing compensates tiny gaps that hurt graph-level topology metrics.
        bridge = F.relu(closed - x)
        # Fine guidance emphasizes small structures for boundary quality.
        detail_guidance = detail * torch.sigmoid(thin)

        fused = self.fuse(torch.cat([x, thin, bridge, detail_guidance], dim=1))
        gate_thin = self.gate_thin(fused)
        gate_bridge = self.gate_bridge(fused)
        gate_detail = self.gate_detail(fused)

        thin_gain = torch.clamp(self.thin_gain, 0.0, 3.0)
        bridge_gain = torch.clamp(self.bridge_gain, 0.0, 3.0)
        detail_gain = torch.clamp(self.detail_gain, 0.0, 3.0)

        # Use subtractive thinning plus additive bridge/detail recovery.
        out = x - thin_gain * gate_thin * thin + bridge_gain * gate_bridge * bridge + detail_gain * gate_detail * detail_guidance
        return out


class BiSeNet(nn.Module):
    def __init__(self, n_classes, *args, **kwargs):
        super(BiSeNet, self).__init__()
        self.cp = ContextPath()
        self.conv_out = BiSeNetOutput(128, 128, n_classes)
        self.conv_out16 = BiSeNetOutput(128, 64, n_classes)
        self.init_weight()

    def forward(self, x, using_xAdditional=False):
        H, W = x.size()[2:]
        feat_res8, feat_cp8, feat_cp16 = self.cp(x)  # here return res3b1 feature
        feat_out = self.conv_out(feat_res8)
        feat_out16 = self.conv_out16(feat_cp8)
        feat_out = F.interpolate(feat_out, (H, W), mode='bilinear', align_corners=True)
        feat_out16 = F.interpolate(feat_out16, (H, W), mode='bilinear', align_corners=True)
        return [feat_out, feat_out16] if using_xAdditional else feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None: nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
        for name, child in self.named_children():
            child_wd_params, child_nowd_params = child.get_params()
            if isinstance(child, FeatureFusionModule) or isinstance(child, BiSeNetOutput):
                lr_mul_wd_params += child_wd_params
                lr_mul_nowd_params += child_nowd_params
            else:
                wd_params += child_wd_params
                nowd_params += child_nowd_params
        return wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params


class BiSeNet_V_DC(nn.Module):
    def __init__(
        self,
        n_classes,
        dc_kernel_size=3,
        dc_k_range=2,
        se_ks_list=(3, 5, 7),
        se_reduction=8,
        se_thin_gain=1.0,
        se_bridge_gain=0.6,
        se_detail_gain=0.5,
        *args,
        **kwargs,
    ):
        super(BiSeNet_V_DC, self).__init__()
        self.cp = ContextPath()
        self.cond_main = ShallowConnectivityConditioner(in_channels=128, reduction=se_reduction)
        self.cond_aux = ShallowConnectivityConditioner(in_channels=128, reduction=se_reduction)
        self.dc_main = DilationConv(
            in_channels=128,
            out_channels=128,
            base_kernel_size=dc_kernel_size,
            k_range=dc_k_range,
            stride=1,
            padding=dc_kernel_size // 2,
            bias=False
        )
        self.dc_aux = DilationConv(
            in_channels=128,
            out_channels=128,
            base_kernel_size=dc_kernel_size,
            k_range=dc_k_range,
            stride=1,
            padding=dc_kernel_size // 2,
            bias=False
        )
        self.se_main = SoftErosionRefine(
            channels=128,
            ks_list=se_ks_list,
            reduction=se_reduction,
            thin_gain=se_thin_gain,
            bridge_gain=se_bridge_gain,
            detail_gain=se_detail_gain,
        )
        self.se_aux = SoftErosionRefine(
            channels=128,
            ks_list=se_ks_list,
            reduction=se_reduction,
            thin_gain=se_thin_gain,
            bridge_gain=se_bridge_gain,
            detail_gain=se_detail_gain,
        )
        self.conv_out = BiSeNetOutput(128, 128, n_classes)
        self.conv_out16 = BiSeNetOutput(128, 64, n_classes)
        self.init_weight()

    def forward(self, x, using_xAdditional=True):
        H, W = x.size()[2:]
        feat_res8, feat_cp8, feat_cp16 = self.cp(x)

        cond_map_main, cond_sp_main, cond_ch_main = self.cond_main(feat_res8)
        feat_res8 = feat_res8 * (1.0 + cond_sp_main) * (1.0 + cond_ch_main)
        feat_res8 = self.dc_main(feat_res8, cond_maps=cond_map_main)
        feat_res8 = self.se_main(feat_res8)

        cond_map_aux, cond_sp_aux, cond_ch_aux = self.cond_aux(feat_cp8)
        feat_cp8 = feat_cp8 * (1.0 + cond_sp_aux) * (1.0 + cond_ch_aux)
        feat_cp8 = self.dc_aux(feat_cp8, cond_maps=cond_map_aux)
        feat_cp8 = self.se_aux(feat_cp8)

        feat_out = self.conv_out(feat_res8)
        feat_out16 = self.conv_out16(feat_cp8)

        feat_out = F.interpolate(feat_out, (H, W), mode='bilinear', align_corners=True)
        feat_out16 = F.interpolate(feat_out16, (H, W), mode='bilinear', align_corners=True)
        return [feat_out, feat_out16] if using_xAdditional else feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if not ly.bias is None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
        for name, child in self.named_children():
            child_wd_params, child_nowd_params = child.get_params() if hasattr(child, 'get_params') else ([], [])
            if isinstance(child, (FeatureFusionModule, BiSeNetOutput)):
                lr_mul_wd_params += child_wd_params
                lr_mul_nowd_params += child_nowd_params
            else:
                wd_params += child_wd_params
                nowd_params += child_nowd_params
        return wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params

if __name__ == "__main__":
    def count_params(model):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total, trainable

    def structure_stats(model):
        n_modules = sum(1 for _ in model.modules())
        n_conv2d = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))
        n_dc = sum(1 for m in model.modules() if isinstance(m, DilationConv))
        return n_modules, n_conv2d, n_dc

    def benchmark_forward(model, x, warmup=10, iters=50):
        model.eval()
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)

            if x.is_cuda:
                torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iters):
                _ = model(x)
            if x.is_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        return elapsed / iters

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print("Device:", device)

    net_base = BiSeNet(6).to(device)
    net_dc = BiSeNet_V_DC(6, dc_kernel_size=3, dc_k_range=2).to(device)
    net_base.eval()
    net_dc.eval()

    in_ten = torch.randn(1, 3, 512, 640, device=device)

    with torch.no_grad():
        out_base, out16_base = net_base(in_ten, using_xAdditional=True)
        out_dc, out16_dc = net_dc(in_ten, using_xAdditional=True)

    print("\n[Output Shape Check]")
    print("BiSeNet      :", tuple(out_base.shape), tuple(out16_base.shape))
    print("BiSeNet_V_DC :", tuple(out_dc.shape), tuple(out16_dc.shape))

    base_total, base_trainable = count_params(net_base)
    dc_total, dc_trainable = count_params(net_dc)

    print("\n[Params Compare]")
    print(f"BiSeNet      - total: {base_total:,}, trainable: {base_trainable:,}")
    print(f"BiSeNet_V_DC - total: {dc_total:,}, trainable: {dc_trainable:,}")
    print(f"Delta        - total: {dc_total - base_total:+,}, trainable: {dc_trainable - base_trainable:+,}")

    t_base = benchmark_forward(net_base, in_ten)
    t_dc = benchmark_forward(net_dc, in_ten)

    print("\n[Latency Compare]")
    print(f"BiSeNet      - {t_base * 1000:.3f} ms / iter")
    print(f"BiSeNet_V_DC - {t_dc * 1000:.3f} ms / iter")
    if t_base > 0:
        print(f"Slowdown     - {((t_dc / t_base) - 1.0) * 100:.2f}%")

    base_modules, base_conv2d, base_dc_layers = structure_stats(net_base)
    dc_modules, dc_conv2d, dc_dc_layers = structure_stats(net_dc)

    print("\n[Structure Compare]")
    print(f"BiSeNet      - modules: {base_modules}, conv2d: {base_conv2d}, DilationConv: {base_dc_layers}")
    print(f"BiSeNet_V_DC - modules: {dc_modules}, conv2d: {dc_conv2d}, DilationConv: {dc_dc_layers}")
    print(f"Delta        - modules: {dc_modules - base_modules:+}, conv2d: {dc_conv2d - base_conv2d:+}, DilationConv: {dc_dc_layers - base_dc_layers:+}")

    base_names = set(dict(net_base.named_modules()).keys())
    dc_names = set(dict(net_dc.named_modules()).keys())
    added_module_names = sorted([name for name in (dc_names - base_names) if name])

    print("\n[Added Modules In BiSeNet_V_DC]")
    for name in added_module_names:
        print("+", name)
    print("=" * 80)