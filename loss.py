#!/usr/bin/python
# -*- encoding: utf-8 -*-
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models






# ================= 感知网络 =================
_vgg16 = models.vgg16(pretrained=True).features.eval()
for p in _vgg16.parameters():
    p.requires_grad = False

def perceptual_loss(x, y, vgg=_vgg16, device="cuda"):
    """
    简单感知损失: conv3_3 特征上的 L1
    x, y: Bx3xHxW
    """
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    if y.shape[1] == 1:
        y = y.repeat(1, 3, 1, 1)
    x, y = x.to(device), y.to(device)
    feat_x = vgg[:16](x)
    feat_y = vgg[:16](y)
    return F.l1_loss(feat_x, feat_y)

def patch_ncc_loss(x, y, kernel=7, eps=1e-6):
    # x,y: Bx1xHxW
    B, C, H, W = x.shape
    unfold = nn.Unfold(kernel_size=kernel, padding=kernel//2)
    xp = unfold(x)  # B x (kernel*kernel) x (H*W)
    yp = unfold(y)
    # normalize patch-wise
    xp_mean = xp.mean(dim=1, keepdim=True)
    yp_mean = yp.mean(dim=1, keepdim=True)
    xp_c = xp - xp_mean
    yp_c = yp - yp_mean
    denom = (torch.sqrt((xp_c**2).sum(dim=1, keepdim=True) * (yp_c**2).sum(dim=1, keepdim=True)) + eps)
    ncc = (xp_c * yp_c).sum(dim=1, keepdim=True) / denom  # B x 1 x (H*W)
    ncc = ncc.view(B, 1, H, W)
    return 1.0 - ncc.mean()



class EnhancedOhemCELoss(nn.Module):
    # ignore_lb=255 加不加无所谓，本来就没有255：已经被切掉了
    def __init__(self, thresh=0.7, n_min=1000, ignore_lb=255, foreground_weight=2.0):
        super(EnhancedOhemCELoss, self).__init__()
        self.thresh = -torch.log(torch.tensor(thresh, dtype=torch.float))
        self.n_min = n_min
        self.ignore_lb = ignore_lb
        self.foreground_weight = foreground_weight
        self.criteria = nn.CrossEntropyLoss(ignore_index=ignore_lb, reduction='none')

    def forward(self, logits, labels):
        N, C, H, W = logits.size()
        loss = self.criteria(logits, labels).view(-1)

        # 为前景像素分配更高权重
        foreground_mask = (labels.view(-1) > 0) & (labels.view(-1) != self.ignore_lb)
        if foreground_mask.sum() > 0:
            loss[foreground_mask] *= self.foreground_weight

        loss, _ = torch.sort(loss, descending=True)
        if loss[self.n_min] > self.thresh:
            loss = loss[loss > self.thresh]
        else:
            loss = loss[:self.n_min]
        return torch.mean(loss)


class EnhancedOhemCELossWithDilation(nn.Module):
    def __init__(self, thresh=0.6,  # 降低阈值，保留更多难样本
                 n_min=1500,  # 增加难样本数量
                 ignore_lb=255,
                 foreground_weight=2.5,  # 提高前景权重
                 dilation_kernel=7,  # 与网络膨胀核匹配（7x7）
                 dilation_iterations=2):  # 增加膨胀迭代次数，扩大标签范围
        super().__init__()
        self.thresh = -torch.log(torch.tensor(thresh, dtype=torch.float32))
        self.n_min = n_min
        self.ignore_lb = ignore_lb
        self.foreground_weight = foreground_weight
        self.criteria = nn.CrossEntropyLoss(ignore_index=ignore_lb, reduction='none')

        # 膨胀核：使用更大的矩形核（与网络的激进膨胀匹配）
        self.dilation_kernel = dilation_kernel
        self.dilation_iterations = dilation_iterations

        # 矩形核（比十字核膨胀范围更大，更激进）
        kernel = torch.ones((1, 1, dilation_kernel, dilation_kernel))
        self.register_buffer('kernel', kernel)

    def dilate_mask(self, mask):
        """更激进的膨胀操作，扩大目标区域范围"""
        mask = mask.float()
        mask = mask.unsqueeze(1)  # [N, 1, H, W]

        for _ in range(self.dilation_iterations):
            mask = F.conv2d(
                mask,
                self.kernel,
                padding=self.dilation_kernel // 2,
                groups=1
            )
            mask = (mask > 0).float()  # 只要核覆盖到目标就膨胀

        return mask.squeeze(1)  # [N, H, W]

    def forward(self, logits, labels):
        N, C, H, W = logits.size()
        # 0背景，1..C-1目标，超范围标签置为忽略，避免CUDA断言
        if labels.dtype != torch.long:
            labels = labels.long()
        original_labels = labels.clone()
        invalid_mask = (original_labels < 0) | (original_labels >= C)
        if invalid_mask.any():
            original_labels[invalid_mask] = self.ignore_lb

        # 1. 创建总目标掩码（所有非零类别都是目标）
        total_foreground_mask = (original_labels > 0) & (original_labels != self.ignore_lb)

        # 2. 更激进的标签膨胀（与网络的边缘膨胀匹配）
        dilated_foreground_mask = self.dilate_mask(total_foreground_mask.float())

        # 3. 确定膨胀区域（允许与其他类别重叠）
        expanded_regions = (dilated_foreground_mask > 0) & ~total_foreground_mask

        # 4. 创建扩展标签（重叠区域保留多个类别标记，通过损失自动学习优先级）
        expanded_labels = original_labels.clone()

        # 为每个类别单独膨胀，允许重叠（不做冲突处理）
        for class_id in torch.unique(original_labels):
            if class_id == 0 or class_id == self.ignore_lb:
                continue

            class_mask = (original_labels == class_id)
            dilated_class_mask = self.dilate_mask(class_mask.float())
            class_expanded_regions = (dilated_class_mask > 0) & ~class_mask & expanded_regions

            # 直接标记，允许与其他类别的膨胀区域重叠
            expanded_labels[class_expanded_regions] = class_id

        # 5. 计算基础损失
        loss = self.criteria(logits, expanded_labels).view(-1)
        total_count = loss.numel()

        # 6. 强化权重策略（重点关注边缘和重叠区域）
        original_foreground = total_foreground_mask.view(-1)
        expanded_foreground = expanded_regions.view(-1)

        # 原始目标区域：最高权重
        if original_foreground.sum() > 0:
            loss[original_foreground] *= self.foreground_weight

        # 膨胀区域（包括重叠区）：更高权重（比原始区域稍低但比之前版本高）
        if expanded_foreground.sum() > 0:
            loss[expanded_foreground] *= (self.foreground_weight * 0.8)  # 从0.7提高到0.8

        # 7. 更宽松的OHEM策略（保留更多难样本）
        loss_sorted, _ = torch.sort(loss, descending=True)
        # 降低筛选阈值，确保更多边缘样本被保留
        if loss_sorted.numel() > self.n_min and loss_sorted[self.n_min] > self.thresh:
            loss = loss[loss > self.thresh]
        else:
            loss = loss_sorted[:self.n_min]

        if loss.numel() == 0:
            zero = torch.tensor(0.0, device=logits.device)
            return zero, {'ohem_keep': 0.0, 'fg_ratio': 0.0}

        loss_mean = torch.mean(loss)
        with torch.no_grad():
            valid_mask = (original_labels != self.ignore_lb)
            fg_ratio = float(((original_labels > 0) & valid_mask).float().mean().item())
            ohem_keep = float(loss.numel() / max(total_count, 1))
        return loss_mean, {'ohem_keep': ohem_keep, 'fg_ratio': fg_ratio}


class ImprovedFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75, ignore_lb=255):
        super(ImprovedFocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_lb = ignore_lb
        self.nll = nn.NLLLoss(ignore_index=ignore_lb)

    def forward(self, logits, labels):
        scores = F.softmax(logits, dim=1)

        # 计算前景和背景的权重
        batch_size = logits.size(0)
        class_weights = torch.ones_like(scores) * (1 - self.alpha)  # 背景权重

        # 为前景类别分配更高权重
        for i in range(1, scores.size(1)):  # 假设0是背景，1-5是车辆
            class_weights[:, i] = self.alpha

        # 对忽略标签位置清零
        ignore_mask = (labels == self.ignore_lb).unsqueeze(1).expand_as(scores)
        class_weights[ignore_mask] = 0

        factor = torch.pow(1. - scores, self.gamma)
        factor = factor * class_weights

        log_score = F.log_softmax(logits, dim=1)
        log_score = factor * log_score
        loss = self.nll(log_score, labels)
        return loss


class MultiClassFocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # List[float] per-class weights
        self.reduction = reduction

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # 获取目标类别的概率和对数概率
        class_mask = F.one_hot(targets, num_classes=logits.size(1))  # [B, H, W, C]
        class_mask = class_mask.permute(0, 3, 1, 2)  # [B, C, H, W]（与probs对齐）
        probs = (probs * class_mask).sum(dim=1)
        log_probs = (log_probs * class_mask).sum(dim=1)

        # 应用alpha权重
        if self.alpha is not None:
            alpha = torch.tensor(self.alpha).to(logits.device)
            alpha_weight = alpha[targets]
        else:
            alpha_weight = 1.0

        # 计算损失
        loss = -alpha_weight * (1 - probs) ** self.gamma * log_probs

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

class BoundaryAwareLoss(nn.Module):
    def __init__(self, ignore_lb=255, boundary_weight=3.0):
        super(BoundaryAwareLoss, self).__init__()
        self.ignore_lb = ignore_lb
        self.boundary_weight = boundary_weight
        self.criteria = nn.CrossEntropyLoss(ignore_index=ignore_lb, reduction='none')
        self.sobel = Sobelxy()

    def forward(self, logits, labels):
        # 基础交叉熵损失
        N, C, H, W = logits.size()
        base_loss = self.criteria(logits, labels)

        # 生成边界掩码（只关注前景和背景的边界）
        labels_oh = F.one_hot(labels.clamp(0, C - 1), C).permute(0, 3, 1, 2).float()
        boundary_map = self.sobel(labels_oh[:, 1:].sum(1, keepdim=True))
        boundary_mask = (boundary_map > 0).squeeze(1).float()

        # 边界区域损失增强
        boundary_loss = base_loss * boundary_mask
        boundary_loss = boundary_loss.sum() / (boundary_mask.sum() + 1e-8)

        # 非边界区域损失
        non_boundary_mask = 1 - boundary_mask
        non_boundary_loss = base_loss * non_boundary_mask
        non_boundary_loss = non_boundary_loss.sum() / (non_boundary_mask.sum() + 1e-8)

        # 组合损失
        loss = non_boundary_loss + self.boundary_weight * boundary_loss
        return loss



# def _ensure_binary_target(target):
#     """
#     Convert target to float tensor with shape [B,1,H,W], values in {0,1}.
#     """
#     if target.dim() == 3:
#         target = target.unsqueeze(1)
#     elif target.dim() == 4 and target.size(1) != 1:
#         target = target[:, :1]
#     return (target > 0).float()

def _ensure_one_hot_target(target: torch.Tensor, num_classes=6) -> torch.Tensor:
    """
    🔥 多分类分割专用 | 将类别索引标签转换为标准 One-Hot 张量
    适配 DroneVehicle 6分类 / 任意多分类任务
    输入：
        - target: 分割标签，格式为 [B, H, W] (类别索引，值=0,1,2...num_classes-1)
        - num_classes: 类别总数（如DroneVehicle=6）
    输出：
        - [B, num_classes, H, W] float 类型 One-Hot 张量（0/1）
    """
    # 1. 维度校验与统一：确保输入是 3维 [B, H, W] 类别索引
    if target.dim() == 4:
        # 若输入是4维，压缩掉单通道维度 [B,1,H,W] → [B,H,W]
        target = target.squeeze(1)
    if target.dim() != 3:
        raise ValueError(f"标签维度必须为 3D [B,H,W] 或 4D [B,1,H,W]，当前为 {target.dim()}D")

    # 1.5 安全钳制：防止越界值触发 F.one_hot CUDA 断言
    target = target.long()
    if target.max() >= num_classes:
        target = target.clone()
        target[target >= num_classes] = 0

    # 2. 转换为 One-Hot 编码 [B, H, W] → [B, C, H, W]
    target_one_hot = torch.nn.functional.one_hot(
        target,  # 标签必须是长整型
        num_classes=num_classes
    ).permute(0, 3, 1, 2)  # 调整维度顺序 [B,H,W,C] → [B,C,H,W]

    # 3. 转为浮点型，匹配预测值的类型
    return target_one_hot.float()


# def _ensure_prob_map(pred):
#     """
#     Convert logits/probability map to [B,1,H,W] probability.
#     """
#     if pred.dim() == 3:
#         pred = pred.unsqueeze(1)
#     if pred.dim() != 4:
#         raise ValueError("pred must be [B,H,W] or [B,1,H,W] or [B,C,H,W]")

#     if pred.size(1) == 1:
#         # If input is logits, apply sigmoid; if already probability in [0,1], keep it.
#         if pred.min() < 0.0 or pred.max() > 1.0:
#             pred = torch.sigmoid(pred)
#         return pred

#     if pred.size(1) == 2:
#         return torch.softmax(pred, dim=1)[:, 1:2]

#     raise ValueError("For road binary segmentation, pred channel must be 1 or 2")
import torch

def _ensure_prob_map(pred: torch.Tensor) -> torch.Tensor:
    """
    🔥 多分类分割专用 | 将网络输出转换为标准概率图
    支持：二分类 / 多分类 (任意类别数C，如DroneVehicle 6类)
    输入格式：
        - [B, H, W]        → 自动升维为 [B, 1, H, W] (二分类)
        - [B, C, H, W]     → 多分类/二分类 logits 或 概率图
    输出：
        - [B, C, H, W]  标准概率图（所有值∈[0,1]，多分类通道和为1）
    """
    # 1. 维度统一处理：3维[B,H,W] → 升维为4维[B,1,H,W]
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)  # 兼容单通道输入
    if pred.dim() != 4:
        raise ValueError(f"输入维度必须为 3D [B,H,W] 或 4D [B,C,H,W]，当前为 {pred.dim()}D")

    B, C, H, W = pred.shape
    is_prob = (pred.min() >= 0.0) and (pred.max() <= 1.0)

    # 2. 单通道 (C=1)：二分类任务 → 使用 Sigmoid
    if C == 1:
        if not is_prob:
            pred = torch.sigmoid(pred)
        return pred

    # 3. 多通道 (C>1)：多分类任务（如6类）→ 使用 Softmax
    # 核心：多分类logits必须经过softmax转为概率，通道和为1
    if not is_prob:
        pred = torch.softmax(pred, dim=1)  # dim=1 对类别通道做归一化
    
    # 4. 返回多分类标准概率图 [B, C, H, W]
    return pred



class IoULoss(nn.Module):
    """
    IoU segmentation loss
    L_iou = 1 - IoU
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        p = _ensure_prob_map(pred)
        t = _ensure_one_hot_target(target, num_classes=p.size(1)).to(p.device)

        inter = (p * t).sum(dim=(2, 3))
        union = (p + t - p * t).sum(dim=(2, 3))
        iou = (inter + self.eps) / (union + self.eps)
        loss = 1.0 - iou
        return loss.mean(), iou.mean()


class EnhancedOhemCELossWithDilation(nn.Module):
    def __init__(self, thresh=0.6,  # 降低阈值，保留更多难样本
                 n_min=1500,  # 增加难样本数量
                 ignore_lb=255,
                 foreground_weight=2.5,  # 提高前景权重
                 dilation_kernel=7,  # 与网络膨胀核匹配（7x7）
                 dilation_iterations=2):  # 增加膨胀迭代次数，扩大标签范围
        super().__init__()
        self.thresh = -torch.log(torch.tensor(thresh, dtype=torch.float32))
        self.n_min = n_min
        self.ignore_lb = ignore_lb
        self.foreground_weight = foreground_weight
        self.criteria = nn.CrossEntropyLoss(ignore_index=ignore_lb, reduction='none')

        # 膨胀核：使用更大的矩形核（与网络的激进膨胀匹配）
        self.dilation_kernel = dilation_kernel
        self.dilation_iterations = dilation_iterations

        # 矩形核（比十字核膨胀范围更大，更激进）
        kernel = torch.ones((1, 1, dilation_kernel, dilation_kernel))
        self.register_buffer('kernel', kernel)

    def dilate_mask(self, mask):
        """更激进的膨胀操作，扩大目标区域范围"""
        mask = mask.float()
        mask = mask.unsqueeze(1)  # [N, 1, H, W]

        for _ in range(self.dilation_iterations):
            mask = F.conv2d(
                mask,
                self.kernel,
                padding=self.dilation_kernel // 2,
                groups=1
            )
            mask = (mask > 0).float()  # 只要核覆盖到目标就膨胀

        return mask.squeeze(1)  # [N, H, W]

    def forward(self, logits, labels):
        N, C, H, W = logits.size()
        # 0背景，1..C-1目标，超范围标签置为忽略，避免CUDA断言
        if labels.dtype != torch.long:
            labels = labels.long()
        original_labels = labels.clone()
        invalid_mask = (original_labels < 0) | (original_labels >= C)
        if invalid_mask.any():
            original_labels[invalid_mask] = self.ignore_lb

        # 1. 创建总目标掩码（所有非零类别都是目标）
        total_foreground_mask = (original_labels > 0) & (original_labels != self.ignore_lb)

        # 2. 更激进的标签膨胀（与网络的边缘膨胀匹配）
        dilated_foreground_mask = self.dilate_mask(total_foreground_mask.float())

        # 3. 确定膨胀区域（允许与其他类别重叠）
        expanded_regions = (dilated_foreground_mask > 0) & ~total_foreground_mask

        # 4. 创建扩展标签（重叠区域保留多个类别标记，通过损失自动学习优先级）
        expanded_labels = original_labels.clone()

        # 为每个类别单独膨胀，允许重叠（不做冲突处理）
        for class_id in torch.unique(original_labels):
            if class_id == 0 or class_id == self.ignore_lb:
                continue

            class_mask = (original_labels == class_id)
            dilated_class_mask = self.dilate_mask(class_mask.float())
            class_expanded_regions = (dilated_class_mask > 0) & ~class_mask & expanded_regions

            # 直接标记，允许与其他类别的膨胀区域重叠
            expanded_labels[class_expanded_regions] = class_id

        # 5. 计算基础损失
        loss = self.criteria(logits, expanded_labels).view(-1)
        total_count = loss.numel()

        # 6. 强化权重策略（重点关注边缘和重叠区域）
        original_foreground = total_foreground_mask.view(-1)
        expanded_foreground = expanded_regions.view(-1)

        # 原始目标区域：最高权重
        if original_foreground.sum() > 0:
            loss[original_foreground] *= self.foreground_weight

        # 膨胀区域（包括重叠区）：更高权重（比原始区域稍低但比之前版本高）
        if expanded_foreground.sum() > 0:
            loss[expanded_foreground] *= (self.foreground_weight * 0.8)  # 从0.7提高到0.8

        # 7. 更宽松的OHEM策略（保留更多难样本）
        loss_sorted, _ = torch.sort(loss, descending=True)
        # 降低筛选阈值，确保更多边缘样本被保留
        if loss_sorted.numel() > self.n_min and loss_sorted[self.n_min] > self.thresh:
            loss = loss[loss > self.thresh]
        else:
            loss = loss_sorted[:self.n_min]

        if loss.numel() == 0:
            zero = torch.tensor(0.0, device=logits.device)
            return zero, {'ohem_keep': 0.0, 'fg_ratio': 0.0}

        loss_mean = torch.mean(loss)
        with torch.no_grad():
            valid_mask = (original_labels != self.ignore_lb)
            fg_ratio = float(((original_labels > 0) & valid_mask).float().mean().item())
            ohem_keep = float(loss.numel() / max(total_count, 1))
        return loss_mean, {'ohem_keep': ohem_keep, 'fg_ratio': fg_ratio}



    


class GeneralizedDiceLoss(nn.Module):
    """
    🔥 通用骰子损失 (GDL) → 专门解决极端类别不平衡
    DroneVehicle小类别分割神器
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        p = _ensure_prob_map(pred)
        t = _ensure_one_hot_target(target, num_classes=p.size(1)).to(p.device)

        # 计算每个类别的像素总数 (用于自动加权)
        total_t = t.sum(dim=(0, 2, 3))  # [C]
        # 自动权重：小类别权重 = 1/(总数²)，数量越少权重越大
        weights = 1.0 / (total_t ** 2 + self.eps)

        # 加权交集、并集
        inter = (weights * (p * t).sum(dim=(2, 3))).sum(dim=1)  # [B]
        union = (weights * (p + t).sum(dim=(2, 3))).sum(dim=1)  # [B]

        gdl = 1 - 2 * (inter + self.eps) / (union + self.eps)
        # 同时计算平均IoU，保持和你原代码输出一致
        iou = ((p*t).sum((2,3)) + self.eps) / ((p+t-p*t).sum((2,3)) + self.eps)
        
        return gdl.mean(), iou.mean()


class BinaryDiceLoss(nn.Module):
    """二分割专用Dice损失: 前景(1) vs 背景(0)"""
    def __init__(self, eps=1e-6, smooth=1.0):
        super().__init__()
        self.eps = eps
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits: [B, 2, H, W] (二分类 logits)
        targets: [B, H, W] (0/1 标签)
        """
        p = torch.softmax(logits, dim=1)[:, 1:2]    # [B,1,H,W] 前景概率
        t = (targets > 0).float().unsqueeze(1)       # [B,1,H,W]
        inter = (p * t).sum(dim=(2, 3))
        union = (p + t).sum(dim=(2, 3))
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        loss = 1.0 - dice
        return loss.mean(), dice.mean()


class MaskWeightedCELoss(nn.Module):
    """
    🔥 SRM 配套损失 | 掩码加权交叉熵损失 (Mask-Weighted Cross Entropy Loss)
    
    【核心】利用 SRM 的 refine_mask 对 CE 损失进行逐像素加权：
      - 精炼强度高的区域 (高不确定性) → 损失权重增大
      - 精炼强度低的区域 (低不确定性) → 损失权重不变
    
    用途：
      搭配 RONet_V9 SRM 后处理模块使用。
      从 model._last_refine_mask 获取精炼掩码。
    
    使用示例 (train loop):
      >> output = model(image)
      >> refine_mask = model._last_refine_mask  # [B, 1, H/4, W/4]
      >> loss_fn = MaskWeightedCELoss(num_classes=6)
      >> loss_val, stat = loss_fn(output, target, refine_mask)
    """
    def __init__(self, ignore_lb=255, base_weight=1.0, mask_weight=2.0):
        super().__init__()
        self.ignore_lb = ignore_lb
        self.base_weight = base_weight
        self.mask_weight = mask_weight
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_lb, reduction='none')

    def forward(self, logits, targets, refinement_mask=None):
        """
        Args:
            logits: [B, C, H, W] 精炼后的预测
            targets: [B, H, W] 标签
            refinement_mask: [B, 1, H_low, W_low] 精炼强度 (来自 SRM 的 _last_refine_mask)
        Returns:
            loss: 标量损失
            stat: 统计 dict
        """
        # 基础 CE 损失 (逐像素)
        loss_pixel = self.ce(logits, targets)  # [B, H, W]

        if refinement_mask is not None:
            # 将精炼掩码上采样到 logits 分辨率
            if refinement_mask.shape[-2:] != logits.shape[-2:]:
                mask_up = F.interpolate(
                    refinement_mask, size=logits.shape[-2:],
                    mode='bilinear', align_corners=False
                )
            else:
                mask_up = refinement_mask

            # mask 加权: mask 值越高 → 不确定性越高 → 权重越大
            mask_weight_map = 1.0 + self.mask_weight * mask_up.squeeze(1)  # [B, H, W]
            loss_pixel = loss_pixel * mask_weight_map

        # 忽略标签处理
        valid_mask = (targets != self.ignore_lb)
        loss = loss_pixel[valid_mask]

        if loss.numel() == 0:
            zero = torch.tensor(0.0, device=logits.device)
            return zero, {'mask_weighted_loss': 0.0}

        loss_mean = loss.mean() * self.base_weight

        with torch.no_grad():
            stat = {
                'mask_weighted_loss': loss_mean.item(),
                'mask_avg': refinement_mask.mean().item() if refinement_mask is not None else 0.0,
            }

        return loss_mean, stat


class MaskWeightedCombinedLoss(nn.Module):
    """
    🔥 SRM 终极配套 | 掩码加权组合损失
    
    【核心】将 MaskWeightedCELoss 与任意现有损失 (IoU / GDice / CE) 组合，
    并用 SRM 的 refine_mask 对总损失做加权。
    
    用途：
      替代原训练代码中的 loss=[IoU_loss, GDice_loss]，
      直接在组合损失内完成 mask 加权。
    
    使用示例 (train loop):
      >> from loss import MaskWeightedCombinedLoss
      >> loss_fn = MaskWeightedCombinedLoss(
      >>     base_losses=[IoU_loss, GDice_loss],
      >>     base_weights=[0.5, 0.5],
      >>     lambda_mask=0.1
      >> )
      >> loss_val, stat = loss_fn(logits, target)
      >> # 模型自动从 model._last_refine_mask 获取 mask
    """
    def __init__(self, base_losses=None, base_weights=None,
                 lambda_mask=0.1, ignore_lb=255):
        super().__init__()
        self.base_losses = base_losses or []
        self.base_weights = base_weights or [1.0 / max(len(self.base_losses), 1)] * len(self.base_losses)
        self.lambda_mask = lambda_mask
        self.ignore_lb = ignore_lb
        self._refine_mask = None

    def set_refine_mask(self, mask):
        """从模型设置精炼掩码"""
        self._refine_mask = mask

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C, H, W] 预测
            targets: [B, H, W] 标签
        Returns:
            total_loss: 标量组合损失
            stat: 统计 dict
        """
        # 基础损失组合
        total_loss = 0.0
        combined_stat = {}
        for i, (loss_fn, w) in enumerate(zip(self.base_losses, self.base_weights)):
            l, s = loss_fn(logits, targets)
            total_loss = total_loss + w * l
            if isinstance(s, dict):
                combined_stat.update({f'loss{i}_{k}': v for k, v in s.items()})
            else:
                combined_stat[f'loss{i}'] = s.item() if hasattr(s, 'item') else s

        # Mask 正则化: 鼓励精炼掩码集中在高不确定性区域
        if self._refine_mask is not None and self.lambda_mask > 0:
            # 掩码熵正则: mask 应该集中在需要精炼的区域
            mask_reg = self._refine_mask.mean()
            total_loss = total_loss + self.lambda_mask * mask_reg
            combined_stat['mask_reg'] = mask_reg.item()
            combined_stat['mask_mean'] = self._refine_mask.mean().item()

        return total_loss, combined_stat


class Sobelxy(nn.Module):
    """Sobel 边缘检测算子 (用于 BoundaryAwareLoss)"""
    def __init__(self):
        super(Sobelxy, self).__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).float().unsqueeze(0).unsqueeze(0)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).float().unsqueeze(0).unsqueeze(0)
        self.register_buffer('kernel_x', kernel_x)
        self.register_buffer('kernel_y', kernel_y)

    def forward(self, x):
        # x: [B, 1, H, W]
        gx = F.conv2d(x, self.kernel_x, padding=1)
        gy = F.conv2d(x, self.kernel_y, padding=1)
        return torch.sqrt(gx**2 + gy**2 + 1e-6)

# ===================== TAPPNet losses =====================

class QualityRegularizationLoss(nn.Module):
    def __init__(self, lambda_entropy=0.1, lambda_comp=0.05):
        super().__init__()
        self.lambda_entropy = lambda_entropy
        self.lambda_comp = lambda_comp

    def forward(self, quality_info):
        alpha = quality_info['alpha']
        beta = quality_info['beta']
        comp = quality_info['comp']
        B = alpha.shape[0]
        probs = torch.stack([alpha.view(B), beta.view(B)], dim=1)
        probs = torch.softmax(probs, dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1).mean()
        comp_val = comp.view(B).mean()
        comp_loss = 1.0 - comp_val
        loss = self.lambda_entropy * entropy + self.lambda_comp * comp_loss
        with torch.no_grad():
            stat = {'q_entropy': entropy.item(), 'q_comp': comp_val.item(), 'q_alpha': alpha.mean().item(), 'q_beta': beta.mean().item()}
        return loss, stat

class TAPPNetCompositeLoss(nn.Module):
    def __init__(self, base_losses=None, base_weights=None, lambda_quality=0.1):
        super().__init__()
        self.base_losses = base_losses or []
        n = len(self.base_losses)
        self.base_weights = base_weights or [1.0 / max(n, 1)] * n
        self.lambda_quality = lambda_quality
        self.quality_loss = QualityRegularizationLoss() if lambda_quality > 0 else None

    def forward(self, logits, target, quality_info=None):
        total_loss = 0.0
        combined_stat = {}
        for i, (loss_fn, w) in enumerate(zip(self.base_losses, self.base_weights)):
            l, s = loss_fn(logits, target)
            total_loss = total_loss + w * l
            if isinstance(s, dict):
                for k, v in s.items():
                    combined_stat['loss' + str(i) + '_' + str(k)] = v
            else:
                combined_stat['loss' + str(i)] = s.item() if hasattr(s, 'item') else s
        if self.quality_loss is not None and quality_info is not None:
            q_loss, q_stat = self.quality_loss(quality_info)
            total_loss = total_loss + self.lambda_quality * q_loss
            combined_stat.update(q_stat)
        return total_loss, combined_stat

