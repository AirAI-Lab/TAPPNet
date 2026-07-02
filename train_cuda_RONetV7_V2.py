#!/usr/bin/python
# -*- encoding: utf-8 -*-
import gc
from PIL import Image
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from tqdm.auto import tqdm


from model_TII import BiSeNet
from RONet_V7_V2 import RONet_V7_V2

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
    GeneralizedDiceLoss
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
# Centralized path definitions
# ------------------------------
# PATHS = {
#     'OBJSEEKER_DIR': osp.join('.', 'model_A520_BiSeNet', 'ObjSeeker'),
#     'OBJSEEKER_MODEL': osp.join('.', 'model_A520_BiSeNet', 'ObjSeeker', 'model_ObjSeeker.pth'),
#     'OBJSEEKER_BEST_META': osp.join('.', 'model_A520_BiSeNet', 'ObjSeeker', 'model_ObjSeeker_best_meta.json'),
#     'OBJSEEKER_OUTPUT_ROOT': r'H:/BaiduNetdiskDownload/DroneVhicle_ALL/objseeker_BiSeNet',
#     'LOG_DIR': './logs/log_list_begin_2026_05_20',
# }
PATHS = {
    'OBJSEEKER_DIR': osp.join('.', 'model_A520_RONetV7_V264', 'ObjSeeker'),
    'OBJSEEKER_MODEL': osp.join('.', 'model_A520_RONetV7_V264', 'ObjSeeker', 'model_ObjSeeker.pth'),
    'OBJSEEKER_BEST_META': osp.join('.', 'model_A520_RONetV7_V264', 'ObjSeeker', 'model_ObjSeeker_best_meta.json'),
    'OBJSEEKER_OUTPUT_ROOT': r'D:/BaiduNetdiskDownload/DroneVhicle_ALL/objseeker__RONetV7_V264',
    'LOG_DIR': './logs/log_list_begin_2026_05_25',
}



NUM_EPOCHS = 300
LR_MIN = 1e-6
LR_MIN_PATIENCE = 10

#------------------------------------------------------------------------------train_objSeeker-----------------------------------------------------------
def train_objSeeker_one_epoch(
    objseekermodel,
    optimizer,
    loss,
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

    # 新增：批量处理控制变量
    batch_buffer = []
    buffer_size = 2  # 每100个batch处理一次

    epoch_iou_sum = 0.0
    epoch_iou_count = 0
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
        # 将数据暂存到buffer中（不立即加载到GPU）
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
                    # RecallOrientedSegmentor 返回 (logits, boundary) 当 return_boundary=True
                    # objSeekerSegResult, _ = objseekermodel(image_fusion, return_boundary=True)
                    objSeekerSegResult = objseekermodel(image_fusion)
                    # if num==0:
                    #     loss_objseeker,stat = obj_stage1_loss(objSeekerSegResult, lb)
                    # else:
                    loss_objseeker,stat = loss[0](objSeekerSegResult, lb)
                    loss_objseeker1,stat1 = loss[1](objSeekerSegResult, lb)
                    loss_objseeker = 0.5*loss_objseeker + 0.5*loss_objseeker1
                    
#                    loss_objseeker = obj_EnhancedOCE_loss(objSeekerSegResult, lb)
#                    stat = loss_objseeker

                    optimizer.zero_grad()
                    scaler.scale(loss_objseeker).backward()

                    # ---------- 2. 再做梯度噪声、裁剪、更新 ----------
                    # 梯度平滑
                    add_gradient_noise(objseekermodel)
                    # 梯度裁剪
                    scaler.unscale_(optimizer)  # 先解除梯度缩放
                    torch.nn.utils.clip_grad_norm_(objseekermodel.parameters(), max_norm=1)  # 裁剪梯度范数
                    # 梯度反馈
                    scaler.step(optimizer) #梯度缩放的优化器更新
                    scaler.update() #动态缩放因子更新

                # Progress
                ed = time.time()
                pbar.update(1)
                # 终极安全版
                if isinstance(stat, dict):
                    details = '  '.join([f'{k}:{v:.2f}' for k, v in stat.items()])
                else:
                    # 单个值：自动处理 tensor / 数字
                    details = f'{stat.item() if hasattr(stat, "item") else stat:.2f}'

                pbar.set_postfix({
                    'loss': f'{loss_objseeker.item():.4f}',
                    'details': details,
                    'dt(s)': f'{(ed - st):.2f}',
                })

                # 统计当前epoch的硬IoU，用于“仅IoU提升才保存权重”
                batch_iou = compute_hard_iou(objSeekerSegResult, lb, ignore_index=255)

                if batch_iou is not None:
                    epoch_iou_sum += batch_iou
                    epoch_iou_count += 1

                st = ed

                # 立即释放不再需要的GPU内存
                del image_fusion, label, lb, objSeekerSegResult, loss_objseeker
                # if device.type == 'cuda':
                #     torch.cuda.empty_cache()
            # 清空buffer
            batch_buffer.clear()

    pbar.close()

    # 按epoch聚合IoU，只有更好时才更新保存权重
    epoch_mean_iou = (epoch_iou_sum / epoch_iou_count) if epoch_iou_count > 0 else -1.0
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

    # ============ 新增指标统计初始化 =============
    class_names = ["background", "car", "truck", "bus", "van", "freight_car"]
    n_classes = len(class_names)
    colors = np.array([
        [0, 0, 0],  # background - 黑色
        [0, 255, 0],  # car - 绿色
        [255, 255, 0],  # truck - 黄色
        [100, 255, 100],  # bus - 绿色
        [0, 0, 255],  # van - 蓝色
        [255, 165, 0]  # freight car - 橙色
    ], dtype=np.uint8)


    run_logger = logger_override if logger_override is not None else logger

    # 设置路径
    objseeker_model_path = model_path if model_path is not None else PATHS['OBJSEEKER_MODEL']
    dir_objSeeker = _get_split_output_dir(PATHS['OBJSEEKER_OUTPUT_ROOT'], 'train')
    
    
    # dir_objSeeker = os.path.join('/home/wn/datasets/Massachusetts', 'objSeeker')

    # 模型加载与设置
    selected_gpu = args1.gpu if gpu_id is None else gpu_id
    device = torch.device(f"cuda:{selected_gpu}" if torch.cuda.is_available() and selected_gpu >= 0 else "cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    # objseekermodel = BiSeNet(n_classes=n_classes).to(device)
    objseekermodel = RONet_V7_V2(num_classes=6, use_modal_branches=True, use_vrpe=True, use_morph_aspp=True).to(device)
    objseekermodel.load_state_dict(
        torch.load(objseeker_model_path, map_location=device),
        strict=False  # 关键：忽略不匹配的权重
    )
    objseekermodel.eval()

    # 数据加载
    test_dataset = ObjSeekerDataset(type)
    test_loader = _build_data_loader(
        dataset=test_dataset,
        batch_size=args1.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    pbar = tqdm(total=len(test_dataset), desc='run_objSeeker_trainSet', unit='img', dynamic_ncols=True)

    

    conf_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    ap50_hit = np.zeros(n_classes, dtype=np.float64)
    ap50_total = np.zeros(n_classes, dtype=np.float64)

    def _safe_div(num, den):
        return float(num / den) if den > 0 else 0.0

    # 开始融合推理
    with torch.no_grad():
        for it, (fused_image, labels, names) in enumerate(test_loader):
            fusion_image = fused_image.to(device)
            # ----------- ObjSeeker 推理 -------------
            # RecallOrientedSegmentor 在 eval 模式需要 return_boundary=True 来获取 logits
            # sal_trained, _ = objseekermodel(fusion_image, return_boundary=True)
            sal_trained = objseekermodel(fusion_image)

            prob = torch.softmax(sal_trained, dim=1)
            pred_classes = torch.argmax(prob, dim=1)  # [B,H,W]


            true_labels = labels.numpy().astype(np.int64)
            pred_np = pred_classes.cpu().numpy().astype(np.int64)
            for b in range(pred_np.shape[0]):
                flat_true = true_labels[b].flatten()
                flat_pred = pred_np[b].flatten()

                valid_mask = (flat_true >= 0) & (flat_true < n_classes)
                if not np.any(valid_mask):
                    continue

                flat_true = flat_true[valid_mask]
                flat_pred = flat_pred[valid_mask]
                cm = np.bincount(
                    flat_true * n_classes + flat_pred,
                    minlength=n_classes ** 2
                ).reshape(n_classes, n_classes)
                conf_matrix += cm

            # AP@0.5: per-image IoU >= 0.5 for classes with GT present
            for k in range(pred_np.shape[0]):
                for class_idx in range(1, n_classes):
                    gt = (true_labels[k] == class_idx)
                    if not np.any(gt):
                        continue
                    pred = (pred_np[k] == class_idx)
                    inter = np.logical_and(gt, pred).sum()
                    union = np.logical_or(gt, pred).sum()
                    iou = inter / union if union > 0 else 0.0
                    ap50_total[class_idx] += 1.0
                    if iou >= 0.5:
                        ap50_hit[class_idx] += 1.0

            # 保存彩色掩码，颜色映射与 run_seg 保持一致
            if save_masks:
                for k in range(len(names)):
                    pred_mask = pred_np[k]
                    mask_color = colors[pred_mask]
                    img = Image.fromarray(mask_color)
                    save_path = os.path.join(dir_objSeeker, f"{os.path.splitext(names[k])[0]}.png")
                    img.save(save_path)

            pbar.update(len(names))

            del fused_image, fusion_image, sal_trained
            torch.cuda.empty_cache()

    pbar.close()

    # ============ 计算分割指标 =============
    total_pixels = np.sum(conf_matrix)
    iou_per_class = []
    ap50_per_class = []
    f1_per_class = []
    dice_per_class = []
    recall_per_class = []
    precision_per_class = []
    fpr_per_class = []
    fnr_per_class = []

    for i in range(n_classes):
        tp = conf_matrix[i, i]
        fp = np.sum(conf_matrix[:, i]) - tp
        fn = np.sum(conf_matrix[i, :]) - tp
        tn = total_pixels - tp - fp - fn

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        iou = _safe_div(tp, tp + fp + fn)
        f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
        dice = f1
        fpr = _safe_div(fp, fp + tn)
        fnr = _safe_div(fn, fn + tp)
        ap50 = _safe_div(ap50_hit[i], ap50_total[i])

        precision_per_class.append(precision)
        recall_per_class.append(recall)
        iou_per_class.append(iou)
        f1_per_class.append(f1)
        dice_per_class.append(dice)
        fpr_per_class.append(fpr)
        fnr_per_class.append(fnr)
        ap50_per_class.append(ap50)

    fg_slice = slice(1, n_classes)
    mean_iou = float(np.mean(iou_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_ap50 = float(np.mean(ap50_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_f1 = float(np.mean(f1_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_dice = float(np.mean(dice_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_recall = float(np.mean(recall_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_precision = float(np.mean(precision_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_fpr = float(np.mean(fpr_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_fnr = float(np.mean(fnr_per_class[fg_slice])) if n_classes > 1 else 0.0

    run_logger.info("\n================ ObjSeeker 分割性能指标 ================")
    run_logger.info(
        f"{'类别':<15}{'IoU':<10}{'AP@0.5':<10}{'F1':<10}{'Dice':<10}"
        f"{'Recall':<10}{'Prec':<10}{'FPR':<10}{'FNR':<10}"
    )
    for i in range(n_classes):
        run_logger.info(
            f"{class_names[i]:<15}"
            f"{iou_per_class[i]:<10.4f}{ap50_per_class[i]:<10.4f}{f1_per_class[i]:<10.4f}"
            f"{dice_per_class[i]:<10.4f}{recall_per_class[i]:<10.4f}{precision_per_class[i]:<10.4f}"
            f"{fpr_per_class[i]:<10.4f}{fnr_per_class[i]:<10.4f}"
        )
    run_logger.info("-" * 45)
    lr_str = f"{lr_value:.6g}" if lr_value is not None else "n/a"
    run_logger.info(
        f"{'平均(前景)':<15}"
        f"{mean_iou:<10.4f}{mean_ap50:<10.4f}{mean_f1:<10.4f}{mean_dice:<10.4f}"
        f"{mean_recall:<10.4f}{mean_precision:<10.4f}{mean_fpr:<10.4f}{mean_fnr:<10.4f}"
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



        # n_classes = 2
    # class_names = ["background", "pre"]  # 假设2个类别
    # colors = np.array([
    #     [0, 0, 0],  # background - 黑色
    #     [0, 255, 0]  # pre - 绿色
    # ], dtype=np.uint8)


    class_names = ["background", "car", "truck", "bus", "van", "freight_car"]
    n_classes = len(class_names)
    colors = np.array([
        [0, 0, 0],  # background - 黑色
        [0, 255, 0],  # car - 绿色
        [255, 255, 0],  # truck - 黄色
        [100, 255, 100],  # bus - 绿色
        [0, 0, 255],  # van - 蓝色
        [255, 165, 0]  # freight car - 橙色
    ], dtype=np.uint8)




    run_logger = logger_override if logger_override is not None else logger

    # 设置路径
    objseeker_model_path = model_path if model_path is not None else PATHS['OBJSEEKER_MODEL']
    # dir_objSeeker = os.path.join('H:\\dataset\\qinzhen\\exercise\\train', 'objSeeker_val')
    dir_objSeeker = _get_split_output_dir(PATHS['OBJSEEKER_OUTPUT_ROOT'], 'val')
    
    
    # dir_objSeeker = os.path.join('/home/wn/datasets/Massachusetts', 'objSeeker')

    # 模型加载与设置
    selected_gpu = args1.gpu if gpu_id is None else gpu_id
    device = torch.device(f"cuda:{selected_gpu}" if torch.cuda.is_available() and selected_gpu >= 0 else "cpu")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    objseekermodel = RONet_V7_V2(num_classes=6, use_modal_branches=True, use_vrpe=True, use_morph_aspp=True).to(device)
    # objseekermodel = BiSeNet(n_classes=n_classes).to(device)
    objseekermodel.load_state_dict(
        torch.load(objseeker_model_path, map_location=device),
        strict=False  # 关键：忽略不匹配的权重
    )
    objseekermodel.eval()

    # 数据加载
    test_dataset = ObjSeekerDataset(type)
    test_loader = _build_data_loader(
        dataset=test_dataset,
        batch_size=args1.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    pbar = tqdm(total=len(test_dataset), desc='run_objSeeker_valSet', unit='img', dynamic_ncols=True)

    # ============ 新增指标统计初始化 =============



    conf_matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    ap50_hit = np.zeros(n_classes, dtype=np.float64)
    ap50_total = np.zeros(n_classes, dtype=np.float64)

    def _safe_div(num, den):
        return float(num / den) if den > 0 else 0.0

    # 开始融合推理
    with torch.no_grad():
        for it, (fused_image, labels, names) in enumerate(test_loader):



            fusion_image = fused_image.to(device)
            # ----------- ObjSeeker 推理 -------------
            # RecallOrientedSegmentor 在 eval 模式需要 return_boundary=True 来获取 logits
            # sal_trained, _ = objseekermodel(fusion_image, return_boundary=True)
            sal_trained = objseekermodel(fusion_image)
            prob = torch.softmax(sal_trained, dim=1)
            pred_classes = torch.argmax(prob, dim=1)  # [B,H,W]

            # 更新混淆矩阵（向量化）
            true_labels = labels.numpy().astype(np.int64)  # [B,H,W]
            pred_np = pred_classes.cpu().numpy().astype(np.int64)
            for b in range(pred_np.shape[0]):
                flat_true_raw = true_labels[b].flatten()
                flat_pred_raw = pred_np[b].flatten()

                valid_mask = (flat_true_raw >= 0) & (flat_true_raw < n_classes)
                if not np.any(valid_mask):
                    continue

                flat_true = flat_true_raw[valid_mask]
                flat_pred = flat_pred_raw[valid_mask]
                cm = np.bincount(
                    flat_true * n_classes + flat_pred,
                    minlength=n_classes ** 2
                ).reshape(n_classes, n_classes)
                conf_matrix += cm

            # AP@0.5: per-image IoU >= 0.5 for classes with GT present
            for k in range(pred_np.shape[0]):
                for class_idx in range(1, n_classes):
                    gt = (true_labels[k] == class_idx)
                    if not np.any(gt):
                        continue
                    pred = (pred_np[k] == class_idx)
                    inter = np.logical_and(gt, pred).sum()
                    union = np.logical_or(gt, pred).sum()
                    iou = inter / union if union > 0 else 0.0
                    ap50_total[class_idx] += 1.0
                    if iou >= 0.5:
                        ap50_hit[class_idx] += 1.0

            # 保存彩色掩码，颜色映射与 run_seg 保持一致
            if save_masks:
                for k in range(len(names)):
                    pred_mask = pred_np[k]
                    mask_color = colors[pred_mask]
                    img = Image.fromarray(mask_color)
                    save_path = os.path.join(dir_objSeeker, f"{os.path.splitext(names[k])[0]}.png")
                    img.save(save_path)

            pbar.update(len(names))

            del fused_image, fusion_image, sal_trained
            torch.cuda.empty_cache()

    pbar.close()

    # ============ 计算分割指标 =============
    total_pixels = np.sum(conf_matrix)
    iou_per_class = []
    ap50_per_class = []
    f1_per_class = []
    dice_per_class = []
    recall_per_class = []
    precision_per_class = []
    fpr_per_class = []
    fnr_per_class = []

    for i in range(n_classes):
        tp = conf_matrix[i, i]
        fp = np.sum(conf_matrix[:, i]) - tp
        fn = np.sum(conf_matrix[i, :]) - tp
        tn = total_pixels - tp - fp - fn

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        iou = _safe_div(tp, tp + fp + fn)
        f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
        dice = f1
        fpr = _safe_div(fp, fp + tn)
        fnr = _safe_div(fn, fn + tp)
        ap50 = _safe_div(ap50_hit[i], ap50_total[i])

        precision_per_class.append(precision)
        recall_per_class.append(recall)
        iou_per_class.append(iou)
        f1_per_class.append(f1)
        dice_per_class.append(dice)
        fpr_per_class.append(fpr)
        fnr_per_class.append(fnr)
        ap50_per_class.append(ap50)

    fg_slice = slice(1, n_classes)
    mean_iou = float(np.mean(iou_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_ap50 = float(np.mean(ap50_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_f1 = float(np.mean(f1_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_dice = float(np.mean(dice_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_recall = float(np.mean(recall_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_precision = float(np.mean(precision_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_fpr = float(np.mean(fpr_per_class[fg_slice])) if n_classes > 1 else 0.0
    mean_fnr = float(np.mean(fnr_per_class[fg_slice])) if n_classes > 1 else 0.0

    run_logger.info("\n================ ObjSeeker 分割性能指标 ================")
    lr_str = f"{lr_value:.6g}" if lr_value is not None else "n/a"
    run_logger.info(f"LR: {lr_str}")
    run_logger.info(
        f"{'类别':<15}{'IoU':<10}{'AP@0.5':<10}{'F1':<10}{'DICE':<10}"
        f"{'Recall':<10}{'Precision':<10}{'FPR':<10}{'FNR':<10}"
    )
    for i in range(n_classes):
        run_logger.info(
            f"{class_names[i]:<15}"
            f"{iou_per_class[i]:<10.4f}"
            f"{ap50_per_class[i]:<10.4f}"
            f"{f1_per_class[i]:<10.4f}"
            f"{dice_per_class[i]:<10.4f}"
            f"{recall_per_class[i]:<10.4f}"
            f"{precision_per_class[i]:<10.4f}"
            f"{fpr_per_class[i]:<10.4f}"
            f"{fnr_per_class[i]:<10.4f}"
        )
    run_logger.info("-" * 45)
    run_logger.info(
        f"{'平均(前景)':<15}"
        f"{mean_iou:<10.4f}"
        f"{mean_ap50:<10.4f}"
        f"{mean_f1:<10.4f}"
        f"{mean_dice:<10.4f}"
        f"{mean_recall:<10.4f}"
        f"{mean_precision:<10.4f}"
        f"{mean_fpr:<10.4f}"
        f"{mean_fnr:<10.4f}"
        f"  lr={lr_str}"
    )
    run_logger.info("=======================================================\n")

    # 释放模型
    del objseekermodel
    torch.cuda.empty_cache()




'''
    命令行参数解析：使用 argparse.ArgumentParser 定义命令行参数，包括模型名称、批量大小、GPU 编号和工作进程数。
    日志设置：设置日志路径为 './logs'，并调用 setup_logger 函数进行日志设置。
    训练循环(epochs)：循环 4 次，每次执行以下操作：
    调用 train_fusion 函数训练融合模型，并打印训练成功信息。
    调用 run_fusion 函数进行图像融合，并打印融合成功信息。
    调用 train_seg 函数训练分割模型，并打印训练成功信息。
    训练完成：循环结束后，打印 training Done! 表示训练完成。
'''
def clear_cuda_memory():
    """释放CUDA内存并进行垃圾回收"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    parser1 = argparse.ArgumentParser(description='Train with pytorch')
    parser1.add_argument('--model_name', '-M', type=str, default='SeAFusion')
    parser1.add_argument('--batch_size', '-B', type=int, default=2)
    parser1.add_argument('--gpu', '-G', type=int, default=0)
    parser1.add_argument('--num_workers', '-j', type=int, default=min(os.cpu_count(), 0))

    parser2 = argparse.ArgumentParser(description='Train with pytorch')
    parser2.add_argument('--model_name', '-M', type=str, default='SeAFusion')
    parser2.add_argument('--batch_size', '-B', type=int, default=2)
    parser2.add_argument('--gpu', '-G', type=int, default=0)
    parser2.add_argument('--num_workers', '-j', type=int, default=min(os.cpu_count(), 0))

    args1 = parser1.parse_args()
    args2 = parser2.parse_args()



    lr_start = 0.001
    total_epochs = 300

    device = torch.device(f"cuda:{args1.gpu}" if torch.cuda.is_available() else "cpu")
    modelpth_o = PATHS['OBJSEEKER_DIR']
    os.makedirs(modelpth_o, exist_ok=True)

    n_classes = 6
    objseekermodel = RONet_V7_V2(num_classes=6, use_modal_branches=True, use_vrpe=True, use_morph_aspp=True).to(device)
    # objseekermodel = BiSeNet(n_classes=n_classes).to(device)

    logger = logging.getLogger()
    logpath = PATHS['LOG_DIR']
    os.makedirs(logpath, exist_ok=True)
    setup_logger(logpath)

    logger.info(
        "objseekermodel Training begin>>>----------------------------------------------------------------------------\n")
    logger.info(f"using objseekermodel-model: {objseekermodel.__class__.__name__}")

    # 可选：加载预训练权重
    if NUM_EPOCHS > 0 and os.path.exists(PATHS['OBJSEEKER_MODEL']):
        load_path_o = PATHS['OBJSEEKER_MODEL']
        objseekermodel.load_state_dict(
            torch.load(load_path_o, map_location=device),
            strict=False
        )
        logger.info(f'Load Pre-trained ObjSeeker Model: {load_path_o}')

    optimizer = torch.optim.Adam(objseekermodel.parameters(), lr=lr_start)
    IoU_loss = IoULoss().to(device)
    GDice_loss = GeneralizedDiceLoss().to(device)
    # Dalited_loss = EnhancedOhemCELossWithDilation().to(device)
    scaler = GradScaler()

    train_dataset = ObjSeekerDataset('train')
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
            loss=[IoU_loss, GDice_loss],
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
