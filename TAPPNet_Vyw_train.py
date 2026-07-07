#!/usr/bin/python
# -*- encoding: utf-8 -*-
"""
TAPPNet Training Script — Adaptive Modality-Aware Fusion
Based on train_cuda_RONetV12.py, adapted for TAPPNet:
    1. Import TAPPNet instead of RONet_V13
    2. TAPPNet forward(training=True) returns (main, aux, quality_info)
    3. Quality info (alpha, beta, comp) logged per batch/epoch
    4. PATHS updated to TAPPNet model directories
"""
import gc
from PIL import Image
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm


from model_TII import BiSeNet
from TAPPNet_Vyw_v2 import TAPPNet
import torch.nn.functional as F

from dataloader_Bi import ObjSeekerDataset

import os
import os.path as osp
import time
import json
import logging
from logger import setup_logger

from loss import (
    BoundaryAwareLoss,
    EnhancedOhemCELoss,
    EnhancedOhemCELossWithDilation,
    IoULoss,
    GeneralizedDiceLoss,
    BinaryDiceLoss,
    QualityRegularizationLoss,
    TAPPNetCompositeLoss,
)


from utils_V416 import (
    _build_data_loader,
    _get_split_output_dir,
    _compute_connectivity_metrics_strict,
    _compute_road_topology_metrics,
    _compute_road_iou,
    _compute_road_ap,
)

import torch
import argparse
import warnings
import torchvision
torchvision.disable_beta_transforms_warning()
warnings.filterwarnings('ignore')

def add_gradient_noise(model, noise_std=0.01):
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.grad.add_(torch.randn_like(p.grad) * noise_std)

def compute_hard_iou(logits, target, ignore_index=255):
    """Compute hard IoU from argmax predictions (binary, ignore_index supported)."""
    with torch.no_grad():
        pred = torch.argmax(logits, dim=1)
        pred = (pred > 0).to(torch.int64)
        gt = (target > 0).to(torch.int64)

        valid = (target != ignore_index)
        if valid.sum() == 0:
            return None

        pred = pred * valid
        gt = gt * valid

        intersection = (pred & gt).sum(dim=(1, 2)).float()
        union = (pred | gt).sum(dim=(1, 2)).float()
        iou = (intersection + 1e-6) / (union + 1e-6)
        return float(iou.mean().item())

# ------------------------------
# Centralized path definitions (TAPPNet)
# ------------------------------
PATHS = {
    'OBJSEEKER_DIR': osp.join('.', 'model_TAPPNet', 'ObjSeeker'),
    'OBJSEEKER_MODEL': osp.join('.', 'model_TAPPNet', 'ObjSeeker', 'model_ObjSeeker.pth'),
    'OBJSEEKER_BEST_META': osp.join('.', 'model_TAPPNet', 'ObjSeeker', 'model_ObjSeeker_best_meta.json'),
    'OBJSEEKER_OUTPUT_ROOT': r'D:/BaiduNetdiskDownload/DroneVhicle_ALL/objseeker__TAPPNet',
    'LOG_DIR': './logs/log_list_begin_2026_06_16',
}



NUM_EPOCHS = 300
LR_MIN = 1e-6
LR_MIN_PATIENCE = 10

#------------------------------------------------------------------------------train_objSeeker-----------------------------------------------------------
def train_objSeeker_one_epoch(
    objseekermodel,
    optimizer,
    loss,
        quality_regularizer,
    scaler,
    train_loader,
    device,
    epo,
    total_epochs,
    lr_start,
    logger,
    num=0,
    objseeker_model_file=None,
    objseeker_best_meta_file=None,
    best_epoch_iou=-1.0,
    best_epoch_idx=-1,
):
    objseekermodel.train()
    st = time.time()

    # 批量处理控制变量
    batch_buffer = []
    buffer_size = 2

    epoch_iou_sum = 0.0
    epoch_iou_count = 0
    # TAPPNet: accumulate quality stats across the epoch
    epoch_alpha_sum = 0.0
    epoch_beta_sum = 0.0
    epoch_comp_sum = 0.0
    epoch_quality_count = 0
    epoch_qloss_sum = 0.0
    epoch_qloss_count = 0
    optimizer.zero_grad()
    lr_this_epo = lr_start * (0.75 ** (epo - 1))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr_this_epo

    pbar = tqdm(
        total=train_loader.n_iter,
        desc=f'train_objSeeker Epoch {epo + 1}/{total_epochs}',
        unit='step',
        dynamic_ncols=True,
    )

    for it, (image_fusions, labels, names) in enumerate(train_loader):
        # 将数据暂存到buffer中
        batch_buffer.append((image_fusions, labels, names))

        # 当buffer积累到2个batch或最后一个batch时进行处理
        if len(batch_buffer) == buffer_size or it == len(train_loader) - 1:
            # 处理buffer中的所有batch
            for i, (image_fusion, label, name) in enumerate(batch_buffer):
                # 将当前batch数据加载到GPU
                image_fusion = image_fusion.to(device)
                label = label.to(device)
                lb = label.squeeze(1)
                with (autocast()):
                    # TAPPNet returns (main, aux, quality_info) during training
                    # objSeekerSegResult, auxSegResult, quality_info = objseekermodel(image_fusion)
                    objSeekerSegResult = objseekermodel(image_fusion)
                    loss_objseeker,stat = loss[0](objSeekerSegResult, lb)

                    optimizer.zero_grad()
                    scaler.scale(loss_objseeker).backward()

                    # ---------- 梯度处理（先 unscale 再操作真实梯度） ----------
                    scaler.unscale_(optimizer)
                    add_gradient_noise(objseekermodel)
                    torch.nn.utils.clip_grad_norm_(objseekermodel.parameters(), max_norm=10)
                    scaler.step(optimizer)
                    scaler.update()

                # Progress
                ed = time.time()
                pbar.update(1)
                # 终极安全版
                if isinstance(stat, dict):
                    details = '  '.join([f'{k}:{v:.2f}' for k, v in stat.items()])
                else:
                    details = f'{stat.item() if hasattr(stat, "item") else stat:.2f}'

                # TAPPNet: append quality scores to progress display


                pbar.set_postfix({
                    'loss': f'{loss_objseeker.item():.4f}',
                    'details': details,
                    'dt(s)': f'{(ed - st):.2f}',
                })

                # 统计当前epoch的硬IoU
                batch_iou = compute_hard_iou(objSeekerSegResult, lb, ignore_index=255)

                if batch_iou is not None:
                    epoch_iou_sum += batch_iou
                    epoch_iou_count += 1

                st = ed

                # 立即释放不再需要的GPU内存
                del image_fusion, label, lb, objSeekerSegResult, loss_objseeker
            # 清空buffer
            batch_buffer.clear()

    pbar.close()

    # 按epoch聚合IoU，只有更好时才更新保存权重
    epoch_mean_iou = (epoch_iou_sum / epoch_iou_count) if epoch_iou_count > 0 else -1.0

    # TAPPNet: compute epoch-average quality stats
    if epoch_quality_count > 0:
        avg_alpha = epoch_alpha_sum / epoch_quality_count
        avg_beta = epoch_beta_sum / epoch_quality_count
        avg_comp = epoch_comp_sum / epoch_quality_count
        logger.info(
            f"ObjSeeker Epoch [{num}/{NUM_EPOCHS}] mean IoU: {epoch_mean_iou:.6f}, "
            f"best IoU: {best_epoch_iou:.6f}, "
            f"quality -> alpha(RGB): {avg_alpha:.4f}, beta(IR): {avg_beta:.4f}, comp: {avg_comp:.4f}"
        )
    else:
        logger.info(
            f"ObjSeeker Epoch [{num}/{NUM_EPOCHS}] mean IoU: {epoch_mean_iou:.6f}, "
            f"best IoU: {best_epoch_iou:.6f}"
        )

    if objseeker_model_file and objseeker_best_meta_file and epoch_mean_iou > best_epoch_iou:
        best_epoch_iou = epoch_mean_iou
        best_epoch_idx = epo + 1
        torch.save(objseekermodel.state_dict(), objseeker_model_file)
        try:
            meta = {
                'best_epoch_iou': float(best_epoch_iou),
                'best_epoch_idx': int(best_epoch_idx),
                'updated_time': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime()),
                'train_round_num': int(num),
            }
            with open(objseeker_best_meta_file, 'w', encoding='utf-8') as f:
                json.dump(meta, f, ensure_ascii=True, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save best meta file: {objseeker_best_meta_file}, err={e}")
        logger.info(
            f"[Best Updated] Epoch {best_epoch_idx}: IoU improved to {best_epoch_iou:.6f}. "
            f"Saved to: {objseeker_model_file}"
        )

    return epoch_mean_iou, best_epoch_iou, best_epoch_idx, lr_this_epo


def run_objSeeker_trainSet(
    type='test',
    model_path=None,
    gpu_id=None,
    logger_override=None,
    lr_value=None,
    save_masks=False,
):
    import numpy as np
    import torch
    from PIL import Image
    import os

    run_logger = logger_override if logger_override is not None else logger

    # 设置路径
    objseeker_model_path = model_path if model_path is not None else PATHS['OBJSEEKER_MODEL']
    dir_objSeeker = _get_split_output_dir(PATHS['OBJSEEKER_OUTPUT_ROOT'], 'train')

    # 模型加载与设置 (二分类: num_classes=2)
    selected_gpu = args1.gpu if gpu_id is None else gpu_id
    device = torch.device(f"cuda:{selected_gpu}" if torch.cuda.is_available() and selected_gpu >= 0 else "cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    objseekermodel = TAPPNet(num_classes=2).to(device)

    # 数据加载
    test_dataset = ObjSeekerDataset(type, binary_mode=True)
    test_loader = _build_data_loader(
        dataset=test_dataset,
        batch_size=args1.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    pbar = tqdm(total=len(test_dataset), desc='run_objSeeker_trainSet', unit='img', dynamic_ncols=True)

    # 二分类混淆矩阵
    conf_matrix = np.zeros((2, 2), dtype=np.int64)

    def _safe_div(num, den):
        return float(num / den) if den > 0 else 0.0

    # 开始融合推理
    with torch.no_grad():
        for it, (fused_image, labels, names) in enumerate(test_loader):
            fusion_image = fused_image.to(device)
            # TAPPNet inference returns single output (no training flag)
            sal_trained = objseekermodel(fusion_image)
            prob = torch.softmax(sal_trained, dim=1)
            pred_classes = torch.argmax(prob, dim=1)  # [B,H,W]

            true_labels = labels.numpy().astype(np.int64)
            pred_np = pred_classes.cpu().numpy().astype(np.int64)
            # 二分类标签: 背景=0, 所有前景=1
            gt_binary = (true_labels > 0).astype(np.int64)
            pred_binary = (pred_np > 0).astype(np.int64)

            for b in range(pred_np.shape[0]):
                flat_gt = gt_binary[b].flatten()
                flat_pred = pred_binary[b].flatten()
                cm = np.bincount(flat_gt * 2 + flat_pred, minlength=4).reshape(2, 2)
                conf_matrix += cm

            # 保存彩色掩码
            if save_masks:
                colors = np.array([[0, 0, 0], [0, 255, 0]], dtype=np.uint8)
                for k in range(len(names)):
                    pred_mask = pred_binary[k]
                    mask_color = colors[pred_mask]
                    img = Image.fromarray(mask_color)
                    save_path = os.path.join(dir_objSeeker, f"{os.path.splitext(names[k])[0]}.png")
                    img.save(save_path)

            pbar.update(len(names))

            del fused_image, fusion_image, sal_trained
            torch.cuda.empty_cache()

    pbar.close()

    # ============ 计算二分类分割指标 =============
    tp = conf_matrix[1, 1]
    fp = conf_matrix[0, 1]
    fn = conf_matrix[1, 0]
    tn = conf_matrix[0, 0]

    precision_val = _safe_div(tp, tp + fp)
    recall_val = _safe_div(tp, tp + fn)
    iou_val = _safe_div(tp, tp + fp + fn)
    f1_val = _safe_div(2 * tp, 2 * tp + fp + fn)
    ap50_val = recall_val
    fpr_val = _safe_div(fp, fp + tn)
    fnr_val = _safe_div(fn, fn + tp)

    run_logger.info("\n================ 二分类分割性能指标 ================")
    run_logger.info(
        f"{'类别':<15}{'IoU':<10}{'AP@0.5':<10}{'F1':<10}{'Dice':<10}"
        f"{'Recall':<10}{'Prec':<10}{'FPR':<10}{'FNR':<10}"
    )
    run_logger.info(
        f"{'前景(1)':<15}"
        f"{iou_val:<10.4f}{ap50_val:<10.4f}{f1_val:<10.4f}"
        f"{f1_val:<10.4f}{recall_val:<10.4f}{precision_val:<10.4f}"
        f"{fpr_val:<10.4f}{fnr_val:<10.4f}"
    )
    run_logger.info("-" * 45)
    lr_str = f"{lr_value:.6g}" if lr_value is not None else "n/a"
    run_logger.info(
        f"{'前景IoU':<15}"
        f"{iou_val:<10.4f}{ap50_val:<10.4f}{f1_val:<10.4f}"
        f"{f1_val:<10.4f}{recall_val:<10.4f}{precision_val:<10.4f}"
        f"{fpr_val:<10.4f}{fnr_val:<10.4f}"
        f"  lr={lr_str}"
    )
    run_logger.info("=======================================================\n")

    # 释放模型
    del objseekermodel
    torch.cuda.empty_cache()




def run_objSeeker_valSet(
    type='val',
    model_path=None,
    gpu_id=None,
    logger_override=None,
    lr_value=None,
    save_masks=False,
):
    import numpy as np
    import torch
    from PIL import Image
    import os

    run_logger = logger_override if logger_override is not None else logger

    # 设置路径
    objseeker_model_path = model_path if model_path is not None else PATHS['OBJSEEKER_MODEL']
    dir_objSeeker = _get_split_output_dir(PATHS['OBJSEEKER_OUTPUT_ROOT'], 'val')

    # 模型加载与设置 (二分类: num_classes=2)
    selected_gpu = args1.gpu if gpu_id is None else gpu_id
    device = torch.device(f"cuda:{selected_gpu}" if torch.cuda.is_available() and selected_gpu >= 0 else "cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    objseekermodel = TAPPNet(num_classes=2).to(device)
    objseekermodel.load_state_dict(
        torch.load(objseeker_model_path, map_location=device),
        strict=False
    )
    objseekermodel.eval()

    # 数据加载
    test_dataset = ObjSeekerDataset(type, binary_mode=True)
    test_loader = _build_data_loader(
        dataset=test_dataset,
        batch_size=args1.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    pbar = tqdm(total=len(test_dataset), desc='run_objSeeker_valSet', unit='img', dynamic_ncols=True)

    # 二分类混淆矩阵
    conf_matrix = np.zeros((2, 2), dtype=np.int64)

    def _safe_div(num, den):
        return float(num / den) if den > 0 else 0.0

    # 开始融合推理
    with torch.no_grad():
        for it, (fused_image, labels, names) in enumerate(test_loader):
            fusion_image = fused_image.to(device)
            # TAPPNet inference returns single output (no training flag)
            sal_trained = objseekermodel(fusion_image)
            prob = torch.softmax(sal_trained, dim=1)
            pred_classes = torch.argmax(prob, dim=1)  # [B,H,W]

            true_labels = labels.numpy().astype(np.int64)
            pred_np = pred_classes.cpu().numpy().astype(np.int64)
            # 二分类标签: 背景=0, 所有前景=1
            gt_binary = (true_labels > 0).astype(np.int64)
            pred_binary = (pred_np > 0).astype(np.int64)

            for b in range(pred_np.shape[0]):
                flat_gt = gt_binary[b].flatten()
                flat_pred = pred_binary[b].flatten()
                cm = np.bincount(flat_gt * 2 + flat_pred, minlength=4).reshape(2, 2)
                conf_matrix += cm

            # 保存彩色掩码
            if save_masks:
                colors = np.array([[0, 0, 0], [0, 255, 0]], dtype=np.uint8)
                for k in range(len(names)):
                    pred_mask = pred_binary[k]
                    mask_color = colors[pred_mask]
                    img = Image.fromarray(mask_color)
                    save_path = os.path.join(dir_objSeeker, f"{os.path.splitext(names[k])[0]}.png")
                    img.save(save_path)

            pbar.update(len(names))

            del fused_image, fusion_image, sal_trained
            torch.cuda.empty_cache()

    pbar.close()

    # ============ 计算二分类分割指标 =============
    tp = conf_matrix[1, 1]
    fp = conf_matrix[0, 1]
    fn = conf_matrix[1, 0]
    tn = conf_matrix[0, 0]

    precision_val = _safe_div(tp, tp + fp)
    recall_val = _safe_div(tp, tp + fn)
    iou_val = _safe_div(tp, tp + fp + fn)
    f1_val = _safe_div(2 * tp, 2 * tp + fp + fn)
    ap50_val = recall_val
    fpr_val = _safe_div(fp, fp + tn)
    fnr_val = _safe_div(fn, fn + tp)

    run_logger.info("\n================ 二分类验证性能指标 ================")
    lr_str = f"{lr_value:.6g}" if lr_value is not None else "n/a"
    run_logger.info(f"LR: {lr_str}")
    run_logger.info(
        f"{'类别':<15}{'IoU':<10}{'AP@0.5':<10}{'F1':<10}{'Dice':<10}"
        f"{'Recall':<10}{'Prec':<10}{'FPR':<10}{'FNR':<10}"
    )
    run_logger.info(
        f"{'前景(1)':<15}"
        f"{iou_val:<10.4f}"
        f"{ap50_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{recall_val:<10.4f}"
        f"{precision_val:<10.4f}"
        f"{fpr_val:<10.4f}"
        f"{fnr_val:<10.4f}"
    )
    run_logger.info("-" * 45)
    run_logger.info(
        f"{'前景IoU':<15}"
        f"{iou_val:<10.4f}"
        f"{ap50_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{recall_val:<10.4f}"
        f"{precision_val:<10.4f}"
        f"{fpr_val:<10.4f}"
        f"{fnr_val:<10.4f}"
        f"  lr={lr_str}"
    )
    run_logger.info("=======================================================\n")

    # 释放模型
    del objseekermodel
    torch.cuda.empty_cache()

def run_objSeeker_valSet_dilated(
    type='val',
    model_path=None,
    gpu_id=None,
    logger_override=None,
    lr_value=None,
    save_masks=False,
    # 膨胀参数：默认与 EnhancedOhemCELossWithDilation 严格对齐
    dilation_kernel=7,
    dilation_iterations=2,
    ignore_lb=255,
):
    import numpy as np
    import torch
    from PIL import Image
    import os
    from scipy.ndimage import binary_dilation

    run_logger = logger_override if logger_override is not None else logger

    # 设置路径
    objseeker_model_path = model_path if model_path is not None else PATHS['OBJSEEKER_MODEL']
    dir_objSeeker = _get_split_output_dir(PATHS['OBJSEEKER_OUTPUT_ROOT'], 'val_dilated')

    # 模型加载与设置 (二分类: num_classes=2)
    selected_gpu = args1.gpu if gpu_id is None else gpu_id
    device = torch.device(f"cuda:{selected_gpu}" if torch.cuda.is_available() and selected_gpu >= 0 else "cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    objseekermodel = TAPPNet(num_classes=2).to(device)
    objseekermodel.load_state_dict(
        torch.load(objseeker_model_path, map_location=device),
        strict=False
    )
    objseekermodel.eval()

    # 数据加载
    test_dataset = ObjSeekerDataset(type, binary_mode=True)
    test_loader = _build_data_loader(
        dataset=test_dataset,
        batch_size=args1.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    pbar = tqdm(total=len(test_dataset), desc='run_objSeeker_valSet_dilated', unit='img', dynamic_ncols=True)

    # 二分类混淆矩阵
    conf_matrix = np.zeros((2, 2), dtype=np.int64)

    def _safe_div(num, den):
        return float(num / den) if den > 0 else 0.0

    # 膨胀结构元：与训练损失的矩形全1核完全等价
    dilate_struct = np.ones((dilation_kernel, dilation_kernel), dtype=bool)

    # 开始推理
    with torch.no_grad():
        for it, (fused_image, labels, names) in enumerate(test_loader):
            fusion_image = fused_image.to(device)
            sal_trained = objseekermodel(fusion_image)
            prob = torch.softmax(sal_trained, dim=1)
            pred_classes = torch.argmax(prob, dim=1)  # [B,H,W]

            true_labels = labels.numpy().astype(np.int64)
            pred_np = pred_classes.cpu().numpy().astype(np.int64)
            pred_binary = (pred_np > 0).astype(np.int64)  # 预测结果保持不变

            # 逐张图对真值标签做膨胀，再计算混淆矩阵
            for b in range(pred_np.shape[0]):
                # 1. 生成原始二值真值（排除忽略标签）
                gt_single = (true_labels[b] > 0) & (true_labels[b] != ignore_lb)
                # 2. 对真值执行形态学膨胀（与训练损失逻辑一致）
                gt_dilated_single = binary_dilation(
                    gt_single,
                    structure=dilate_struct,
                    iterations=dilation_iterations
                ).astype(np.int64)

                flat_gt = gt_dilated_single.flatten()
                flat_pred = pred_binary[b].flatten()
                cm = np.bincount(flat_gt * 2 + flat_pred, minlength=4).reshape(2, 2)
                conf_matrix += cm

            # 保存彩色掩码（保存的仍然是原始预测，不做膨胀）
            if save_masks:
                colors = np.array([[0, 0, 0], [0, 255, 0]], dtype=np.uint8)
                for k in range(len(names)):
                    pred_mask = pred_binary[k]
                    mask_color = colors[pred_mask]
                    img = Image.fromarray(mask_color)
                    save_path = os.path.join(dir_objSeeker, f"{os.path.splitext(names[k])[0]}_dilated.png")
                    img.save(save_path)

            pbar.update(len(names))

            del fused_image, fusion_image, sal_trained
            torch.cuda.empty_cache()

    pbar.close()

    # ============ 计算二分类分割指标（逻辑与原函数完全一致）=============
    tp = conf_matrix[1, 1]
    fp = conf_matrix[0, 1]
    fn = conf_matrix[1, 0]
    tn = conf_matrix[0, 0]

    precision_val = _safe_div(tp, tp + fp)
    recall_val = _safe_div(tp, tp + fn)
    iou_val = _safe_div(tp, tp + fp + fn)
    f1_val = _safe_div(2 * tp, 2 * tp + fp + fn)
    ap50_val = recall_val
    fpr_val = _safe_div(fp, fp + tn)
    fnr_val = _safe_div(fn, fn + tp)

    run_logger.info("\n================ 膨胀标签验证性能指标 ================")
    lr_str = f"{lr_value:.6g}" if lr_value is not None else "n/a"
    run_logger.info(f"LR: {lr_str}")
    run_logger.info(f"膨胀参数: kernel={dilation_kernel}, iterations={dilation_iterations}")
    run_logger.info(
        f"{'类别':<15}{'IoU':<10}{'AP@0.5':<10}{'F1':<10}{'Dice':<10}"
        f"{'Recall':<10}{'Prec':<10}{'FPR':<10}{'FNR':<10}"
    )
    run_logger.info(
        f"{'前景(1)':<15}"
        f"{iou_val:<10.4f}"
        f"{ap50_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{recall_val:<10.4f}"
        f"{precision_val:<10.4f}"
        f"{fpr_val:<10.4f}"
        f"{fnr_val:<10.4f}"
    )
    run_logger.info("-" * 45)
    run_logger.info(
        f"{'前景IoU':<15}"
        f"{iou_val:<10.4f}"
        f"{ap50_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{f1_val:<10.4f}"
        f"{recall_val:<10.4f}"
        f"{precision_val:<10.4f}"
        f"{fpr_val:<10.4f}"
        f"{fnr_val:<10.4f}"
        f"  lr={lr_str}"
    )
    run_logger.info("=======================================================\n")

    # 释放模型
    del objseekermodel
    torch.cuda.empty_cache()


'''
    命令行参数解析：使用 argparse.ArgumentParser 定义命令行参数，包括模型名称、批量大小、GPU 编号和工作进程数。
    日志设置：设置日志路径为 './logs'，并调用 setup_logger 函数进行日志设置。
    训练循环(epochs)：循环 NUM_EPOCHS 次，每次执行以下操作：
    调用 train_objSeeker_one_epoch 函数训练分割模型，并打印训练成功信息。
    调用 run_objSeeker_valSet 函数进行验证评估，并打印验证成功信息。
    训练完成：循环结束后，打印 training Done! 表示训练完成。
'''
def clear_cuda_memory():
    """释放CUDA内存并进行垃圾回收"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    parser1 = argparse.ArgumentParser(description='Train TAPPNet with pytorch')
    parser1.add_argument('--model_name', '-M', type=str, default='SeAFusion')
    parser1.add_argument('--batch_size', '-B', type=int, default=2)
    parser1.add_argument('--gpu', '-G', type=int, default=0)
    parser1.add_argument('--num_workers', '-j', type=int, default=min(os.cpu_count(), 0))

    parser2 = argparse.ArgumentParser(description='Train TAPPNet with pytorch')
    parser2.add_argument('--model_name', '-M', type=str, default='SeAFusion')
    parser2.add_argument('--batch_size', '-B', type=int, default=2)
    parser2.add_argument('--gpu', '-G', type=int, default=0)
    parser2.add_argument('--num_workers', '-j', type=int, default=min(os.cpu_count(), 0))

    args1 = parser1.parse_args()
    args2 = parser2.parse_args()

    selected_gpu = args1.gpu
    device = torch.device(f"cuda:{selected_gpu}" if torch.cuda.is_available() and selected_gpu >= 0 else "cpu")
    if device.type == 'cuda':
        print(f"Using GPU {selected_gpu}: {torch.cuda.get_device_name(selected_gpu)}")
    else:
        print("Using CPU")


    lr_start = 0.001
    total_epochs = 300
    n_classes = 2
    # TAPPNet: simpler instantiation — all features enabled by default
    objseekermodel = TAPPNet(num_classes=2).to(device)

    logger = logging.getLogger()
    logpath = PATHS['LOG_DIR']
    os.makedirs(logpath, exist_ok=True)
    setup_logger(logpath)

    # 可选：加载预训练权重
    if NUM_EPOCHS > 0 and os.path.exists(PATHS['OBJSEEKER_MODEL']):
        load_path_o = PATHS['OBJSEEKER_MODEL']
        objseekermodel.load_state_dict(
            torch.load(load_path_o, map_location=device),
            strict=False
        )
        logger.info(f'Load Pre-trained ObjSeeker Model: {load_path_o}')

    logger.info(
        "objseekermodel Training begin>>>----------------------------------------------------------------------------\n")
    logger.info(f"using objseekermodel-model: {objseekermodel.__class__.__name__}")

    optimizer = torch.optim.Adam(objseekermodel.parameters(), lr=lr_start)
    # IoU_loss = IoULoss().to(device)
    # BinaryDice_loss = BinaryDiceLoss().to(device)
    EnhancedOhemCELossWithDilation_loss = EnhancedOhemCELossWithDilation().to(device)
    quality_regularizer = QualityRegularizationLoss().to(device)
    scaler = GradScaler()

    train_dataset = ObjSeekerDataset('train', binary_mode=True)
    print(f"Training dataset length: {train_dataset.length}", flush=True)
    train_loader = _build_data_loader(
        dataset=train_dataset,
        batch_size=args1.batch_size,
        shuffle=True,
        num_workers=args1.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    train_loader.n_iter = len(train_loader)

    objseeker_model_file = PATHS['OBJSEEKER_MODEL']
    objseeker_best_meta_file = PATHS['OBJSEEKER_BEST_META']
    best_epoch_iou = -1.0
    best_epoch_idx = -1

    # 从历史best元信息恢复，保证多次调用时延续最优IoU基线
    if os.path.exists(objseeker_best_meta_file):
        try:
            with open(objseeker_best_meta_file, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            best_epoch_iou = float(meta.get('best_epoch_iou', -1.0))
            best_epoch_idx = int(meta.get('best_epoch_idx', -1))
            logger.info(
                f"Load historical best IoU from meta: {best_epoch_iou:.6f} "
                f"(epoch={best_epoch_idx})"
            )
        except Exception as e:
            logger.warning(f"Failed to load best meta file: {objseeker_best_meta_file}, err={e}")

    low_lr_count = 0

    for i in range(NUM_EPOCHS):

        epoch_mean_iou, best_epoch_iou, best_epoch_idx, lr_this_epo = train_objSeeker_one_epoch(
            objseekermodel=objseekermodel,
            optimizer=optimizer,
            loss=[EnhancedOhemCELossWithDilation_loss],
              quality_regularizer=quality_regularizer,
            scaler=scaler,
            train_loader=train_loader,
            device=device,
            epo=i,
            total_epochs=total_epochs,
            lr_start=lr_start,
            logger=logger,
            num=i,
            objseeker_model_file=objseeker_model_file,
            objseeker_best_meta_file=objseeker_best_meta_file,
            best_epoch_iou=best_epoch_iou,
            best_epoch_idx=best_epoch_idx,
        )
        clear_cuda_memory()
        print("|{0} Train ObjSeeker Model Sucessfully~!".format(i + 1), flush=True)

        # run_objSeeker_trainSet('test')
        # clear_cuda_memory()
        # print("|{0} ObjSeeker Image Sucessfully~!".format(i + 1), flush=True)

        flag = False
        if i%10==0:
            flag = True

        run_objSeeker_valSet('val', lr_value=lr_this_epo, save_masks=flag)
        clear_cuda_memory()
        print("|{0} ObjSeeker Image Sucessfully~!".format(i + 1), flush=True)

        run_objSeeker_valSet_dilated('val', lr_value=lr_this_epo, save_masks=flag)
        clear_cuda_memory()
        print("|{0} ObjSeeker Image Sucessfully~!".format(i + 1), flush=True)

        if lr_this_epo < LR_MIN:
            low_lr_count += 1
        else:
            low_lr_count = 0

        if low_lr_count >= LR_MIN_PATIENCE:
            logger.info(
                f"Early stop: lr below {LR_MIN} for {LR_MIN_PATIENCE} consecutive epochs."
            )
            break

    print("training Done!")
