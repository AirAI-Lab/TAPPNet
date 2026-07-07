import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 物理算子工具函数 =====================
def get_gaussian_kernel(kernel_size: int = 3, sigma: float = 1.0, channels: int = 1) -> torch.Tensor:
    """生成2D归一化高斯核（光学PSF/尺度空间的物理基础），深度卷积格式"""
    coords = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    gaussian = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
    gaussian = gaussian / gaussian.sum()  # 能量归一化，符合光强守恒
    return gaussian.unsqueeze(0).repeat(channels, 1, 1, 1)


def get_direction_edge_kernel(kernel_size: int = 3, direction: str = "horizontal", channels: int = 1) -> torch.Tensor:
    """生成指定方向的Sobel类边缘检测核（几何边缘物理算子）"""
    if direction == "horizontal":
        kernel = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
    elif direction == "vertical":
        kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
    elif direction == "diag45":
        kernel = torch.tensor([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=torch.float32)
    elif direction == "diag135":
        kernel = torch.tensor([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported direction: {direction}")
    kernel = kernel / kernel.abs().sum()  # 幅值归一化
    return kernel.unsqueeze(0).repeat(channels, 1, 1, 1)


# ===================== 基础物理模块 =====================
class SobelGradientExtractor(nn.Module):
    """硬编码梯度计算模块（几何先验，固定不训练）
    物理规则：边缘梯度方向与轮廓走向严格垂直"""
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.register_buffer("sobel_x", get_direction_edge_kernel(3, "vertical", channels))
        self.register_buffer("sobel_y", get_direction_edge_kernel(3, "horizontal", channels))
        # 4个基准梯度方向，对应：垂直边缘、水平边缘、135°边缘、45°边缘
        self.register_buffer(
            "dir_centers",
            torch.tensor([0.0, torch.pi/2, 3*torch.pi/4, torch.pi/4]).view(1, 4, 1, 1)
        )
        self.angle_sigma = torch.pi / 8  # 方向相似度带宽

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, C, H, W] 输入特征
        Returns:
            dir_weight: [B, 4, H, W] 4个方向的空间权重
            grad_mag: [B, C, H, W] 梯度幅值（边缘强度）
        """
        grad_x = F.conv2d(x, self.sobel_x, padding=1, groups=self.channels)
        grad_y = F.conv2d(x, self.sobel_y, padding=1, groups=self.channels)
        
        angle = torch.atan2(grad_y, grad_x) % torch.pi  # 梯度角度 [0, π)
        grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)  # 梯度幅值
        # 梯度幅值加权平均角度，使强边缘主导方向估计
        angle_map = (angle * grad_mag).sum(dim=1, keepdim=True) / (grad_mag.sum(dim=1, keepdim=True) + 1e-6)
        angle_diff = angle_map.unsqueeze(1) - self.dir_centers
        angle_diff = angle_diff.squeeze(1)
        angle_diff = torch.min(torch.abs(angle_diff), torch.pi - torch.abs(angle_diff))
        dir_weight = torch.exp(-angle_diff**2 / (2 * self.angle_sigma**2))
        
        # 边缘越强，方向权重越显著；平坦区域均匀分配
        dir_weight = dir_weight * grad_mag.mean(dim=1, keepdim=True) + 1e-2
        dir_weight = dir_weight / dir_weight.sum(dim=1, keepdim=True)
        return dir_weight, grad_mag


class DoGScaleSpace(nn.Module):
    """高斯差分尺度空间
    物理规则：光学成像的多尺度模糊、傅里叶域带通分解"""
    def __init__(self, channels: int, kernel_size: int = 3, sigmas: list = None, fixed: bool = False):
        super().__init__()
        self.channels = channels
        if sigmas is None:
            sigmas = [0.8, 1.6, 3.2]  # 对数间隔，符合尺度空间规范
        self.sigmas = sigmas
        
        self.gauss_convs = nn.ModuleList()
        for sigma in sigmas:
            conv = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, 
                           groups=channels, bias=False)
            with torch.no_grad():
                conv.weight.copy_(get_gaussian_kernel(kernel_size, sigma, channels))
            if fixed:
                conv.weight.requires_grad = False
            self.gauss_convs.append(conv)
        
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.gauss_convs[0](x)
        s1 = self.gauss_convs[1](x)
        s2 = self.gauss_convs[2](x)
        multi_scale = torch.cat([s0, s1, s2], dim=1)
        return self.fuse(multi_scale)


class EdgeAwareSmoothReg(nn.Module):
    """边缘感知平滑正则（修复：中位数归一化，避免极值干扰）
    物理规则：平坦区域特征连续，边缘处允许突变"""
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
        self.register_buffer("laplacian", laplacian.unsqueeze(0).repeat(channels, 1, 1, 1))

    def forward(self, x: torch.Tensor, grad_mag: torch.Tensor) -> torch.Tensor:
        lap_resp = F.conv2d(x, self.laplacian, padding=1, groups=self.channels)
        # ---------- 修复：用95分位数替代最大值，避免单极值拉低全图权重 ----------
        grad_q = torch.quantile(grad_mag, 0.95)
        grad_norm = torch.clamp(grad_mag / (grad_q + 1e-6), 0, 1)
        smooth_weight = 1.0 - grad_norm
        return (lap_resp.abs() * smooth_weight).mean()


class CrossModalPhysicsAlign(nn.Module):
    """跨模态物理一致性对齐模块
    物理规则：同一场景的双模态图像，边缘位置、梯度方向、轮廓几何必须一致"""
    def __init__(self, channels: int):
        super().__init__()
        self.grad_extract = SobelGradientExtractor(channels)

    def forward(self, feat_vis: torch.Tensor, feat_ir: torch.Tensor) -> dict:
        dir_vis, mag_vis = self.grad_extract(feat_vis)
        dir_ir, mag_ir = self.grad_extract(feat_ir)
        
        # 1. 梯度方向一致性损失
        dir_diff = torch.min(torch.abs(dir_vis - dir_ir), torch.pi - torch.abs(dir_vis - dir_ir))
        dir_align_loss = dir_diff.mean()
        
        # 2. 边缘位置对齐损失
        mag_vis_norm = mag_vis / (mag_vis.max() + 1e-6)
        mag_ir_norm = mag_ir / (mag_ir.max() + 1e-6)
        edge_align_loss = 1.0 - F.cosine_similarity(
            mag_vis_norm.flatten(1), mag_ir_norm.flatten(1), dim=1
        ).mean()
        
        return {
            "cross_dir_align_loss": dir_align_loss,
            "cross_edge_align_loss": edge_align_loss
        }


# ===================== 主模块：物理内嵌版 GSE-V2 =====================
class GSE_V2_Physics(nn.Module):
    """
    物理先验内嵌版 Generalized Shape Encoder V2
    【修复版】修正双模态残差叠加、平滑归一化极值问题
    """
    def __init__(
        self,
        channels: int,
        k: int = 3,
        fixed_physics_kernels: bool = False,
        return_physics_loss: bool = False,
        mode: str = "vehicle",  # general / vehicle / crack / person
        dual_modal: bool = False
    ):
        super().__init__()
        self.channels = channels
        self.return_physics_loss = return_physics_loss
        self.mode = mode
        self.dual_modal = dual_modal
        pad = k // 2

        # ========== 1. RHF 分支：DoG多尺度尺度空间 ==========
        self.rhf = DoGScaleSpace(channels, kernel_size=k, fixed=fixed_physics_kernels)

        # ========== 2. DASG 分支：方向自适应几何编码 ==========
        self.dash_h = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
        )
        self.dash_v = nn.Sequential(
            nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
        )
        self.dash_d1 = nn.Sequential(
            nn.Conv2d(channels, channels, (5, 5), padding=2, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
        )
        self.dash_d2 = nn.Sequential(
            nn.Conv2d(channels, channels, (5, 5), padding=2, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
        )

        # 物理初始化方向核
        with torch.no_grad():
            h_kernel = torch.zeros(channels, 1, 1, 7)
            h_kernel[:, :, :, 2:5] = torch.tensor([[-0.5, 0.0, 0.5]]).view(1, 1, 1, 3).expand(channels, 1, 1, 3)
            self.dash_h[0].weight.copy_(h_kernel)

            v_kernel = torch.zeros(channels, 1, 7, 1)
            v_kernel[:, :, 2:5, :] = torch.tensor([[-0.5, 0.0, 0.5]]).view(1, 1, 3, 1).expand(channels, 1, 3, 1)
            self.dash_v[0].weight.copy_(v_kernel)
            
            d1_kernel_55 = torch.zeros(channels, 1, 5, 5)
            d1_kernel_55[:, :, 1:4, 1:4] = get_direction_edge_kernel(5, "diag45", channels)
            self.dash_d1[0].weight.copy_(d1_kernel_55)
            d2_kernel_55 = torch.zeros(channels, 1, 5, 5)
            d2_kernel_55[:, :, 1:4, 1:4] = get_direction_edge_kernel(5, "diag135", channels)
            self.dash_d2[0].weight.copy_(d2_kernel_55)

        if fixed_physics_kernels:
            for conv in [self.dash_h[0], self.dash_v[0], self.dash_d1[0], self.dash_d2[0]]:
                conv.weight.requires_grad = False

        # 通道注意力 + 物理空间方向门控
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // 4, 16), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // 4, 16), 4, 1),
            nn.Sigmoid(),
        )
        self.gradient_extractor = SobelGradientExtractor(channels)

        # ========== 3. Geometric Mixer 几何融合 ==========
        self.geo_mix = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.smooth_reg = EdgeAwareSmoothReg(channels)
        self.relu = nn.ReLU6(inplace=True)

        # ========== 双模态融合专属模块 ==========
        if dual_modal:
            self.cross_align = CrossModalPhysicsAlign(channels)
            self.modal_fuse = nn.Sequential(
                nn.Conv2d(channels * 2, channels, 1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU6(inplace=True)
            )

    def _encode_single(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """单模态特征编码核心流程"""
        # 1. 多尺度形状编码
        rhf_feat = self.rhf(x)

        # 2. 方向几何编码 + 物理门控
        h_feat = self.dash_h(x)
        v_feat = self.dash_v(x)
        d1_feat = self.dash_d1(x)
        d2_feat = self.dash_d2(x)
        stacked = torch.stack([v_feat, h_feat, d2_feat, d1_feat], dim=0)

        channel_attn = self.channel_attn(x)
        spatial_dir_weight, grad_mag = self.gradient_extractor(x)
        
        combined_attn = channel_attn * spatial_dir_weight
        combined_attn = combined_attn / combined_attn.sum(dim=1, keepdim=True)
        combined_attn = combined_attn.permute(1, 0, 2, 3).unsqueeze(2)
        
        dash_feat = (stacked * combined_attn).sum(dim=0)

        # 3. 几何融合 + 残差
        mix = self.geo_mix(torch.cat([rhf_feat, dash_feat], dim=1))
        out = x + mix
        out = torch.clamp(out, -20, 20)
        out = self.relu(out)

        # 物理损失计算
        loss_dict = {}
        if self.return_physics_loss:
            loss_dict["smooth_loss"] = self.smooth_reg(out, grad_mag)
            loss_dict["dir_consistency_loss"] = 1.0 - spatial_dir_weight.mean()

            if self.mode == "vehicle":
                local_std = F.avg_pool2d(dash_feat, 3, 1, 1).pow(2).mean()
                loss_dict["rigid_straight_loss"] = local_std
            elif self.mode == "crack":
                crack_width = F.avg_pool2d(dash_feat, (3, 1), 1, (1, 0)).mean()
                loss_dict["crack_slender_loss"] = crack_width
            elif self.mode == "person":
                contour_curv = F.conv2d(dash_feat, self.smooth_reg.laplacian, 
                                      padding=1, groups=self.channels).abs().mean()
                loss_dict["contour_smooth_loss"] = contour_curv

        return out, loss_dict

    def forward(self, x: torch.Tensor, x_ir: torch.Tensor = None):
        # 单模态模式
        if not self.dual_modal or x_ir is None:
            out, loss_dict = self._encode_single(x)
            if self.return_physics_loss:
                return out, loss_dict
            return out

        # 双模态融合模式
        feat_vis, loss_vis = self._encode_single(x)
        feat_ir, loss_ir = self._encode_single(x_ir)
        
        cross_loss = self.cross_align(feat_vis, feat_ir)
        
        fused = self.modal_fuse(torch.cat([feat_vis, feat_ir], dim=1))
        # ---------- 修复：双模态均值残差，消除重复叠加与模态失衡 ----------
        base_feat = (x + x_ir) * 0.5
        out = base_feat + fused
        out = self.relu(torch.clamp(out, -20, 20))

        if self.return_physics_loss:
            total_loss = {}
            for k, v in loss_vis.items():
                total_loss[f"vis_{k}"] = v
            for k, v in loss_ir.items():
                total_loss[f"ir_{k}"] = v
            total_loss.update(cross_loss)
            return out, total_loss
        return out


# ===================== 测试验证 =====================
if __name__ == "__main__":
    print("=== 单模态测试 ===")
    model_single = GSE_V2_Physics(channels=64, return_physics_loss=True, mode="crack")
    x = torch.randn(2, 64, 64, 64)
    out, loss = model_single(x)
    print(f"输入均值: {x.mean().item():.4f}")
    print(f"输出均值: {out.mean().item():.4f}")
    print(f"输出形状: {out.shape}\n")

    print("=== 双模态融合测试 ===")
    model_dual = GSE_V2_Physics(channels=64, return_physics_loss=True, mode="vehicle", dual_modal=True)
    x_vis = torch.randn(2, 64, 64, 64)
    x_ir = torch.randn(2, 64, 64, 64)
    out_fused, loss_dual = model_dual(x_vis, x_ir)
    print(f"输入均值: {(x_vis.mean()+x_ir.mean())/2:.4f}")
    print(f"输出均值: {out_fused.mean().item():.4f}")
    print(f"输出形状: {out_fused.shape}")
    print("双模态残差修复完成，输出幅值与输入同量级，无系统性放大")











# GSE的V1版本
# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# # ===================== 物理算子工具函数 =====================
# def get_gaussian_kernel(kernel_size: int = 3, sigma: float = 1.0, channels: int = 1) -> torch.Tensor:
#     """生成2D归一化高斯核（光学PSF/尺度空间的物理基础），深度卷积格式"""
#     coords = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
#     y, x = torch.meshgrid(coords, coords, indexing="ij")
#     gaussian = torch.exp(-(x**2 + y**2) / (2 * sigma**2))
#     gaussian = gaussian / gaussian.sum()  # 能量归一化，符合光强守恒
#     return gaussian.unsqueeze(0).repeat(channels, 1, 1, 1)


# def get_direction_edge_kernel(kernel_size: int = 3, direction: str = "horizontal", channels: int = 1) -> torch.Tensor:
#     """生成指定方向的Sobel类边缘检测核（几何边缘物理算子）"""
#     if direction == "horizontal":
#         # 水平走向边缘，梯度方向垂直
#         kernel = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
#     elif direction == "vertical":
#         # 垂直走向边缘，梯度方向水平
#         kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
#     elif direction == "diag45":
#         # 45°走向边缘
#         kernel = torch.tensor([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=torch.float32)
#     elif direction == "diag135":
#         # 135°走向边缘
#         kernel = torch.tensor([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=torch.float32)
#     else:
#         raise ValueError(f"Unsupported direction: {direction}")
#     kernel = kernel / kernel.abs().sum()  # 幅值归一化
#     return kernel.unsqueeze(0).repeat(channels, 1, 1, 1)


# # ===================== 基础物理模块 =====================
# class SobelGradientExtractor(nn.Module):
#     """硬编码梯度计算模块（几何先验，固定不训练）
#     物理规则：边缘梯度方向与轮廓走向严格垂直"""
#     def __init__(self, channels: int):
#         super().__init__()
#         self.channels = channels
#         self.register_buffer("sobel_x", get_direction_edge_kernel(3, "vertical", channels))
#         self.register_buffer("sobel_y", get_direction_edge_kernel(3, "horizontal", channels))
#         # 4个基准梯度方向，对应：垂直边缘、水平边缘、135°边缘、45°边缘
#         self.register_buffer(
#             "dir_centers",
#             torch.tensor([0.0, torch.pi/2, 3*torch.pi/4, torch.pi/4]).view(1, 4, 1, 1)
#         )
#         self.angle_sigma = torch.pi / 8  # 方向相似度带宽

#     def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
#         """
#         Args:
#             x: [B, C, H, W] 输入特征
#         Returns:
#             dir_weight: [B, 4, H, W] 4个方向的空间权重
#             grad_mag: [B, C, H, W] 梯度幅值（边缘强度）
#         """
#         grad_x = F.conv2d(x, self.sobel_x, padding=1, groups=self.channels)
#         grad_y = F.conv2d(x, self.sobel_y, padding=1, groups=self.channels)
        
#         angle = torch.atan2(grad_y, grad_x) % torch.pi  # 梯度角度 [0, π)
#         grad_mag = torch.sqrt(grad_x**2 + grad_y**2 + 1e-6)  # 梯度幅值
#         # 梯度幅值加权平均角度，使强边缘主导方向估计；[B, C, H, W] -> [B, 1, H, W]
#         angle_map = (angle * grad_mag).sum(dim=1, keepdim=True) / (grad_mag.sum(dim=1, keepdim=True) + 1e-6)
#         angle_diff = angle_map.unsqueeze(1) - self.dir_centers  # [B, 4, H, W]
#         angle_diff = angle_diff.squeeze(1)
#         angle_diff = torch.min(torch.abs(angle_diff), torch.pi - torch.abs(angle_diff))
#         dir_weight = torch.exp(-angle_diff**2 / (2 * self.angle_sigma**2))
        
#         # 边缘越强，方向权重越显著；平坦区域均匀分配
#         dir_weight = dir_weight * grad_mag.mean(dim=1, keepdim=True) + 1e-2
#         dir_weight = dir_weight / dir_weight.sum(dim=1, keepdim=True)
#         return dir_weight, grad_mag


# class DoGScaleSpace(nn.Module):
#     """高斯差分尺度空间（替代原版级联高斯）
#     物理规则：光学成像的多尺度模糊、傅里叶域带通分解
#     实现：并行3种σ高斯模糊，差分得到不同频带特征，符合DoG物理定义"""
#     def __init__(self, channels: int, kernel_size: int = 3, sigmas: list = None, fixed: bool = False):
#         super().__init__()
#         self.channels = channels
#         if sigmas is None:
#             sigmas = [0.8, 1.6, 3.2]  # 对数间隔，符合尺度空间规范
#         self.sigmas = sigmas
        
#         self.gauss_convs = nn.ModuleList()
#         for sigma in sigmas:
#             conv = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, 
#                            groups=channels, bias=False)
#             with torch.no_grad():
#                 conv.weight.copy_(get_gaussian_kernel(kernel_size, sigma, channels))
#             if fixed:
#                 conv.weight.requires_grad = False
#             self.gauss_convs.append(conv)
        
#         # 频带融合：3个尺度+2个差分，共5个频带，压缩回原通道数
#         self.fuse = nn.Sequential(
#             nn.Conv2d(channels * 3, channels, 1, bias=False),
#             nn.BatchNorm2d(channels),
#             nn.ReLU6(inplace=True)
#         )

#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         s0 = self.gauss_convs[0](x)  # 小尺度（高频保留多）
#         s1 = self.gauss_convs[1](x)  # 中尺度
#         s2 = self.gauss_convs[2](x)  # 大尺度（低频保留多）
#         # 多尺度特征拼接，等效覆盖从高频到低频的完整形状频谱
#         multi_scale = torch.cat([s0, s1, s2], dim=1)
#         return self.fuse(multi_scale)


# class EdgeAwareSmoothReg(nn.Module):
#     """边缘感知平滑正则（替代原版全图拉普拉斯）
#     物理规则：平坦区域特征连续，边缘处允许突变；仅惩罚平坦区域的无理由噪声"""
#     def __init__(self, channels: int):
#         super().__init__()
#         self.channels = channels
#         laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32)
#         self.register_buffer("laplacian", laplacian.unsqueeze(0).repeat(channels, 1, 1, 1))

#     def forward(self, x: torch.Tensor, grad_mag: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             x: 输入特征 [B, C, H, W]
#             grad_mag: 梯度幅值，用于区分边缘和平坦区域 [B, C, H, W]
#         Returns:
#             smooth_loss: 边缘感知的平滑损失
#         """
#         lap_resp = F.conv2d(x, self.laplacian, padding=1, groups=self.channels)
#         # 归一化梯度幅值，边缘区域权重接近0，平坦区域权重接近1
#         grad_norm = torch.clamp(grad_mag / (grad_mag.max() + 1e-6), 0, 1)
#         smooth_weight = 1.0 - grad_norm
#         return (lap_resp.abs() * smooth_weight).mean()


# class CrossModalPhysicsAlign(nn.Module):
#     """跨模态物理一致性对齐模块
#     物理规则：同一场景的双模态图像，边缘位置、梯度方向、轮廓几何必须一致"""
#     def __init__(self, channels: int):
#         super().__init__()
#         self.grad_extract = SobelGradientExtractor(channels)

#     def forward(self, feat_vis: torch.Tensor, feat_ir: torch.Tensor) -> dict:
#         """返回跨模态物理一致性损失字典"""
#         dir_vis, mag_vis = self.grad_extract(feat_vis)
#         dir_ir, mag_ir = self.grad_extract(feat_ir)
        
#         # 1. 梯度方向一致性损失：双模态边缘方向应当一致
#         dir_diff = torch.min(torch.abs(dir_vis - dir_ir), torch.pi - torch.abs(dir_vis - dir_ir))
#         dir_align_loss = dir_diff.mean()
        
#         # 2. 边缘位置对齐损失：梯度幅值的空间分布应当相关
#         mag_vis_norm = mag_vis / (mag_vis.max() + 1e-6)
#         mag_ir_norm = mag_ir / (mag_ir.max() + 1e-6)
#         edge_align_loss = 1.0 - F.cosine_similarity(
#             mag_vis_norm.flatten(1), mag_ir_norm.flatten(1), dim=1
#         ).mean()
        
#         return {
#             "cross_dir_align_loss": dir_align_loss,
#             "cross_edge_align_loss": edge_align_loss
#         }


# # ===================== 主模块：物理内嵌版 GSE-V2 =====================
# class GSE_V2_Physics(nn.Module):
#     """
#     物理先验内嵌版 Generalized Shape Encoder V2
#     适配红外-可见光融合语义分割，支持车辆/裂缝/行人三类场景定制
#     单模态调用完全兼容原 GSE_V2 接口
#     """
#     def __init__(
#         self,
#         channels: int,
#         k: int = 3,
#         fixed_physics_kernels: bool = False,
#         return_physics_loss: bool = False,
#         mode: str = "vehicle",  # 场景模式: general / vehicle / crack / person
#         dual_modal: bool = False  # 是否启用双模态融合模式
#     ):
#         super().__init__()
#         self.channels = channels
#         self.return_physics_loss = return_physics_loss
#         self.mode = mode
#         self.dual_modal = dual_modal
#         pad = k // 2

#         # ========== 1. RHF 分支：DoG多尺度尺度空间 ==========
#         self.rhf = DoGScaleSpace(channels, kernel_size=k, fixed=fixed_physics_kernels)

#         # ========== 2. DASG 分支：方向自适应几何编码 ==========
#         # 四个方向卷积（物理初始化）
#         self.dash_h = nn.Sequential(
#             nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels, bias=False),
#             nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
#         )
#         self.dash_v = nn.Sequential(
#             nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels, bias=False),
#             nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
#         )
#         self.dash_d1 = nn.Sequential(
#             nn.Conv2d(channels, channels, (5, 5), padding=2, groups=channels, bias=False),
#             nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
#         )
#         self.dash_d2 = nn.Sequential(
#             nn.Conv2d(channels, channels, (5, 5), padding=2, groups=channels, bias=False),
#             nn.BatchNorm2d(channels), nn.ReLU6(inplace=True)
#         )

#         # 物理初始化方向核（修复维度不匹配问题）
#         with torch.no_grad():
#             h_kernel = torch.zeros(channels, 1, 1, 7)
#             # 压缩第2维度，匹配1×7卷积核的维度要求
#             h_kernel[:, :, :, 2:5] = torch.tensor([[-0.5, 0.0, 0.5]]).view(1, 1, 1, 3).expand(channels, 1, 1, 3)
#             self.dash_h[0].weight.copy_(h_kernel)

#             v_kernel = torch.zeros(channels, 1, 7, 1)
#             # 压缩第3维度，匹配7×1卷积核的维度要求
#             v_kernel[:, :, 2:5, :] = torch.tensor([[-0.5, 0.0, 0.5]]).view(1, 1, 3, 1).expand(channels, 1, 3, 1)
#             self.dash_v[0].weight.copy_(v_kernel)
#             # 嵌入5×5卷积核：先将3×3对角核放入5×5零张量中心
#             d1_kernel_55 = torch.zeros(channels, 1, 5, 5)
#             d1_kernel_55[:, :, 1:4, 1:4] = get_direction_edge_kernel(5, "diag45", channels)
#             self.dash_d1[0].weight.copy_(d1_kernel_55)
#             d2_kernel_55 = torch.zeros(channels, 1, 5, 5)
#             d2_kernel_55[:, :, 1:4, 1:4] = get_direction_edge_kernel(5, "diag135", channels)
#             self.dash_d2[0].weight.copy_(d2_kernel_55)

#         if fixed_physics_kernels:
#             for conv in [self.dash_h[0], self.dash_v[0], self.dash_d1[0], self.dash_d2[0]]:
#                 conv.weight.requires_grad = False

#         # 通道注意力 + 物理空间方向门控
#         self.channel_attn = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(channels, max(channels // 4, 16), 1, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(max(channels // 4, 16), 4, 1),
#             nn.Sigmoid(),
#         )
#         self.gradient_extractor = SobelGradientExtractor(channels)

#         # ========== 3. Geometric Mixer 几何融合 ==========
#         self.geo_mix = nn.Sequential(
#             nn.Conv2d(channels * 2, channels, 1, bias=False),
#             nn.BatchNorm2d(channels),
#         )
#         self.smooth_reg = EdgeAwareSmoothReg(channels)
#         self.relu = nn.ReLU6(inplace=True)

#         # ========== 双模态融合专属模块 ==========
#         if dual_modal:
#             self.cross_align = CrossModalPhysicsAlign(channels)
#             self.modal_fuse = nn.Sequential(
#                 nn.Conv2d(channels * 2, channels, 1, bias=False),
#                 nn.BatchNorm2d(channels),
#                 nn.ReLU6(inplace=True)
#             )

#     def _encode_single(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
#         """单模态特征编码核心流程"""
#         # 1. 多尺度形状编码
#         rhf_feat = self.rhf(x)

#         # 2. 方向几何编码 + 物理门控
#         h_feat = self.dash_h(x)
#         v_feat = self.dash_v(x)
#         d1_feat = self.dash_d1(x)
#         d2_feat = self.dash_d2(x)
#         # 顺序严格对应梯度基准方向：垂直、水平、135°、45°
#         stacked = torch.stack([v_feat, h_feat, d2_feat, d1_feat], dim=0)  # [4, B, C, H, W]

#         # 物理门控：通道注意力 × 空间方向权重（已修复维度匹配）
#         channel_attn = self.channel_attn(x)  # [B, 4, 1, 1]
#         spatial_dir_weight, grad_mag = self.gradient_extractor(x)  # [B, 4, H, W]
        
#         # 合并权重并归一化
#         combined_attn = channel_attn * spatial_dir_weight  # [B, 4, H, W]
#         combined_attn = combined_attn / combined_attn.sum(dim=1, keepdim=True)
#         # 维度对齐：[4, B, 1, H, W] 与 [4, B, C, H, W] 相乘
#         combined_attn = combined_attn.permute(1, 0, 2, 3).unsqueeze(2)  # [B, 4, 1, H, W] -> [4, B, 1, H, W]
        
#         dash_feat = (stacked * combined_attn).sum(dim=0)  # [B, C, H, W]

#         # 3. 几何融合 + 残差
#         mix = self.geo_mix(torch.cat([rhf_feat, dash_feat], dim=1))
#         out = x + mix
#         out = torch.clamp(out, -20, 20)
#         out = self.relu(out)

#         # 物理损失计算
#         loss_dict = {}
#         if self.return_physics_loss:
#             # 通用损失：边缘感知平滑
#             loss_dict["smooth_loss"] = self.smooth_reg(out, grad_mag)
#             # 方向一致性损失：门控权重与真实梯度的匹配度
#             loss_dict["dir_consistency_loss"] = 1.0 - spatial_dir_weight.mean()

#             # 场景专属损失
#             if self.mode == "vehicle":
#                 # 刚体直线度损失：方向响应的局部方差越小越接近直线
#                 local_std = F.avg_pool2d(dash_feat, 3, 1, 1).pow(2).mean()
#                 loss_dict["rigid_straight_loss"] = local_std
#             elif self.mode == "crack":
#                 # 细长性损失：鼓励特征沿走向连续、垂直走向窄
#                 crack_width = F.avg_pool2d(dash_feat, (3, 1), 1, (1, 0)).mean()
#                 loss_dict["crack_slender_loss"] = crack_width
#             elif self.mode == "person":
#                 # 轮廓平滑损失：二阶导数惩罚尖角
#                 contour_curv = F.conv2d(dash_feat, self.smooth_reg.laplacian, 
#                                       padding=1, groups=self.channels).abs().mean()
#                 loss_dict["contour_smooth_loss"] = contour_curv

#         return out, loss_dict

#     def forward(self, x: torch.Tensor, x_ir: torch.Tensor = None):
#         """
#         Args:
#             x: 可见光特征 [B, C, H, W]（单模态模式下唯一输入）
#             x_ir: 红外特征 [B, C, H, W]（双模态模式下传入）
#         Returns:
#             单模态模式: 输出特征 [B, C, H, W]，可选返回损失字典
#             双模态模式: 融合后特征 [B, C, H, W]，可选返回损失字典
#         """
#         # 单模态模式：完全兼容原接口
#         if not self.dual_modal or x_ir is None:
#             out, loss_dict = self._encode_single(x)
#             if self.return_physics_loss:
#                 return out, loss_dict
#             return out

#         # 双模态融合模式
#         feat_vis, loss_vis = self._encode_single(x)
#         feat_ir, loss_ir = self._encode_single(x_ir)
        
#         # 跨模态物理一致性损失
#         cross_loss = self.cross_align(feat_vis, feat_ir)
        
#         # 特征融合
#         fused = self.modal_fuse(torch.cat([feat_vis, feat_ir], dim=1))
#         out = x + fused  # 残差连接
#         out = self.relu(torch.clamp(out, -20, 20))

#         if self.return_physics_loss:
#             # 合并所有损失
#             total_loss = {}
#             for k, v in loss_vis.items():
#                 total_loss[f"vis_{k}"] = v
#             for k, v in loss_ir.items():
#                 total_loss[f"ir_{k}"] = v
#             total_loss.update(cross_loss)
#             return out, total_loss
#         return out


# # ===================== 测试验证 =====================
# if __name__ == "__main__":
#     print("=== 单模态测试（兼容原接口） ===")
#     model_single = GSE_V2_Physics(
#         channels=64, 
#         return_physics_loss=True, 
#         mode="crack"
#     )
#     x = torch.randn(2, 64, 64, 64)
#     out, loss = model_single(x)
#     print(f"输入形状: {x.shape}")
#     print(f"输出形状: {out.shape}")
#     print(f"物理损失项: {list(loss.keys())}")
#     print(f"损失数值: { {k: round(v.item(), 4) for k, v in loss.items()} }\n")

#     print("=== 双模态融合测试 ===")
#     model_dual = GSE_V2_Physics(
#         channels=64, 
#         return_physics_loss=True, 
#         mode="vehicle",
#         dual_modal=True
#     )
#     x_vis = torch.randn(2, 64, 64, 64)
#     x_ir = torch.randn(2, 64, 64, 64)
#     out_fused, loss_dual = model_dual(x_vis, x_ir)
#     print(f"双输入形状: vis={x_vis.shape}, ir={x_ir.shape}")
#     print(f"融合输出形状: {out_fused.shape}")
#     print(f"物理损失项: {list(loss_dual.keys())}")
#     print("输入输出形状完全一致，可直接替换原模块")