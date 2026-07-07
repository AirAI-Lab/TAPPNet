import sys; sys.path.insert(0,'.'); sys.path.insert(0,'D:\\myDataManager\\vscodeProject\\Code_PaperTGRS')
import torch
import torch.nn.functional as F
from RONet_V5 import RONet_V5, MorphDilatedASPP

m = RONet_V5(num_classes=6).eval()
x = torch.randn(1,4,512,512)

with torch.no_grad():
    c2,c3,c4,c5 = m.main_backbone(x)
    print('c3 shape:', c3.shape)

    red = m.morph_aspp_c3.reduce(c3)
    print('reduce:', red.shape)

    B,C,H,W = red.shape
    k3 = m.morph_aspp_c3.kernel_3x3
    print('k3 shape:', k3.shape)
    out3 = m.morph_aspp_c3.relu(m.morph_aspp_c3.bn3(F.conv2d(red, k3, padding=1, groups=C)))
    print('out3:', out3.shape)

    k5 = m.morph_aspp_c3.morph_dilate_kernel(k3, expand=1)
    print('k5 shape:', k5.shape)
    out5 = m.morph_aspp_c3.relu(m.morph_aspp_c3.bn5(F.conv2d(red, k5, padding=2, groups=C)))
    print('out5:', out5.shape)

    k7 = m.morph_aspp_c3.morph_dilate_kernel(k3, expand=2)
    print('k7 shape:', k7.shape)
    out7 = m.morph_aspp_c3.relu(m.morph_aspp_c3.bn7(F.conv2d(red, k7, padding=3, groups=C)))
    print('out7:', out7.shape)

    out_g = m.morph_aspp_c3.global_conv(m.morph_aspp_c3.global_pool(red))
    out_g = F.interpolate(out_g, size=(H,W), mode='bilinear', align_corners=False)
    print('out_g:', out_g.shape)

    cat = torch.cat([out3,out5,out7,out_g], dim=1)
    print('cat:', cat.shape)

    out = m.morph_aspp_c3.fuse(cat)
    print('morph_aspp_c3 output:', out.shape)
    print('c3:', c3.shape)
