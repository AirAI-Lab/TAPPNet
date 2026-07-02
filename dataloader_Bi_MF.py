# coding:utf-8
"""
MFNet (ir_seg_dataset) dataloader for HSD-Seg.
指定单类别二分类版本：初始化时传入 target_class，仅分割该类别
返回格式:
    (image_fusion [4, H, W] float32, label [H, W] long, name str)

数据集目录结构:
    images/   4通道 RGBT PNG (RGB+T 合并在同一张多通道 PNG 中)
    labels/   二值标签 PNG (与 images 同名)
    train.txt / val.txt / test.txt   每行一个 basename (无扩展名)
"""
import os
import torch
from torch.utils.data.dataset import Dataset
import numpy as np
from PIL import Image
import cv2


class ObjSeekerDataset(Dataset):
    """
    MFNet 红外-可见光单类别二分类分割数据集

    图像为 4 通道 PNG (R, G, B, T), 标签为原始9类标注 PNG。
    初始化指定 target_class 后，标签自动转为二值：
        1 = 目标类别, 0 = 背景 (包含其他所有类别)
    返回格式:
        image_fusion: [4, H, W] float32, 范围 [0, 1]
        label:        [H, W]    long,    值 {0, 1}
        name:         str, 文件 basename
    """

    def __init__(self, split='train',
                 target_class='car',
                 data_root='D:/BaiduNetdiskDownload/ir_seg_dataset',
                 cache_size=0):
        super().__init__()
        assert split in ('train', 'val', 'test'), \
            f'split must be "train"|"val"|"test", got "{split}"'

        # 数据集原始所有类别（索引对应标签值）
        self.all_class_names = [
            'unlabeled', 'car', 'person', 'bike',
            'curve', 'car_stop', 'guardrail', 'color_cone', 'bump',
        ]
        # 校验目标类别合法性
        assert target_class in self.all_class_names, \
            f'target_class 必须为以下之一: {self.all_class_names}\n当前传入: "{target_class}"'

        self.split = split
        self.target_class = target_class
        self.target_idx = self.all_class_names.index(target_class)  # 目标类别对应的原始标签值
        self.data_root = data_root
        self.img_dir = os.path.join(data_root, 'images')
        self.lbl_dir = os.path.join(data_root, 'labels')
        self.target_size = (640, 480)  # (width, height)

        # 二分类任务类别定义
        self.class_names = ['background', target_class]
        self.num_classes = 2

        # 缓存 (默认关闭)
        self.cache_size = max(0, int(cache_size))
        self.cache = {} if self.cache_size > 0 else None
        self.cache_order = [] if self.cache_size > 0 else None

        # ---------- 读取 split 文件并过滤有效样本 ----------
        split_file = os.path.join(data_root, f'{split}.txt')
        with open(split_file, 'r', encoding='utf-8') as f:
            basenames = [line.strip() for line in f if line.strip()]

        self.samples = []  # [(img_path, lbl_path, basename), ...]
        for bn in basenames:
            img_path = os.path.join(self.img_dir, f'{bn}.png')
            lbl_path = os.path.join(self.lbl_dir, f'{bn}.png')
            if os.path.isfile(img_path) and os.path.isfile(lbl_path):
                self.samples.append((img_path, lbl_path, bn))

        self.length = len(self.samples)

    # ------------------------------------------------------------------
    # 辅助函数
    # ------------------------------------------------------------------
    def _resize_image(self, image):
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)

    def _resize_label(self, label):
        return cv2.resize(label, self.target_size, interpolation=cv2.INTER_NEAREST)

    def _normalize_label(self, label):
        """
        标签归一化：仅目标类别为前景(1)，其余所有像素均为背景(0)
        """
        if label.ndim == 3:
            label = label[..., 0]
        label = label.astype(np.uint8, copy=False)

        # 超出原始类别范围的值视为背景
        if np.any(label > 8):
            label = label.copy()
            label[label > 8] = 0

        # 二值化：仅匹配目标类别的像素置为1
        binary = np.zeros_like(label)
        binary[label == self.target_idx] = 1
        return binary

    def _load_item(self, index):
        if self.cache is not None and index in self.cache:
            return self.cache[index]

        img_path, lbl_path, basename = self.samples[index]

        # ---------- 读取 4 通道 RGBT 图像 ----------
        pil_img = Image.open(img_path)
        image = np.array(pil_img)

        # 兼容不同通道数的图像
        if image.ndim == 2:
            # 灰度图 → 复制为 4 通道
            image = np.stack([image] * 4, axis=-1)
        elif image.shape[-1] == 3:
            # 3 通道 → 补零 T 通道
            t_ch = np.zeros((*image.shape[:2], 1), dtype=image.dtype)
            image = np.concatenate([image, t_ch], axis=-1)
        elif image.shape[-1] == 4:
            pass  # 正好 4 通道 (R, G, B, T)
        elif image.shape[-1] > 4:
            image = image[..., :4]

        image = self._resize_image(image)

        # ---------- 读取并归一化标签 ----------
        label_img = Image.open(lbl_path)
        label = np.array(label_img)
        label = self._resize_label(label)
        label = self._normalize_label(label)

        # ---------- 拼接为 [4, H, W] float32, 范围 [0,1] ----------
        image_fusion = image.astype(np.float32).transpose((2, 0, 1)) / 255.0

        name = basename
        item = (image_fusion, label, name)

        if self.cache is not None:
            if len(self.cache_order) >= self.cache_size:
                old_idx = self.cache_order.pop(0)
                self.cache.pop(old_idx, None)
            self.cache[index] = item
            self.cache_order.append(index)

        return item

    def __getitem__(self, index):
        item = self._load_item(index)
        image_fusion, label, name = item
        return (
            torch.from_numpy(image_fusion),   # [4, H, W] float32
            torch.from_numpy(label).long(),    # [H, W]    long
            name,
        )

    def __len__(self):
        return self.length


# ======================================================================
# 快速验证
# ======================================================================
if __name__ == '__main__':
    # 测试多个不同目标类别
    test_classes = ['car', 'person', 'guardrail']
    for target_cls in test_classes:
        print(f'========== 目标类别: {target_cls} ==========')
        for split in ('train', 'val', 'test'):
            ds = ObjSeekerDataset(split=split, target_class=target_cls)
            print(f'[{split}] 样本数: {len(ds)}  (类别数={ds.num_classes}, 类别名={ds.class_names})')
            if len(ds) > 0:
                img, lbl, name = ds[0]
                print(f'  图像: shape={img.shape}, dtype={img.dtype}, 数值范围 [{img.min():.2f}, {img.max():.2f}]')
                print(f'  标签: shape={lbl.shape}, dtype={lbl.dtype}, 唯一值 {lbl.unique().tolist()}')
                print(f'  文件名: {name}')
        print()