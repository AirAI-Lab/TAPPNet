# coding:utf-8
"""
MFNet (ir_seg_dataset) dataloader for HSD-Seg.
保持与 dataloader_Bi_Crack.py 相同的返回格式:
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
    MFNet 红外-可见光二分类分割数据集

    图像为 4 通道 PNG (R, G, B, T), 标签为二值 PNG。
    返回格式与 ObjSeekerDataset 一致:
        image_fusion: [4, H, W] float32, 范围 [0, 1]
        label:        [H, W]    long,    值 {0, 1}
        name:         str, 文件 basename
    """

    def __init__(self, split='train',
                 binary_mode = False,
                 data_root='D:/BaiduNetdiskDownload/ir_seg_dataset',
                 cache_size=0):
        super().__init__()
        assert split in ('train', 'val', 'test'), \
            f'split must be "train"|"val"|"test", got "{split}"'

        self.split = split
        self.binary_mode = binary_mode
        self.data_root = data_root
        self.img_dir = os.path.join(data_root, 'images')
        self.lbl_dir = os.path.join(data_root, 'labels')
        self.target_size = (640, 480)  # (width, height)

        self.class_names = [
            'unlabeled', 'car', 'person', 'bike',
            'curve', 'car_stop', 'guardrail', 'color_cone', 'bump',
        ]
        self.num_classes = len(self.class_names)  # 9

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
        标签归一化:
            binary_mode=True:  所有非零 → 1  (二分类)
            binary_mode=False: 保留原始 0-8 类别索引 (9 类分割)
        """
        if label.ndim == 3:
            label = label[..., 0]
        label = label.astype(np.uint8, copy=False)

        if self.binary_mode:
            binary = np.zeros_like(label)
            binary[label > 0] = 1
            return binary

        # 多类模式: 超出范围的值视为背景
        if np.any(label > 8):
            label = label.copy()
            label[label > 8] = 0
        return label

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
    for split in ('train', 'val', 'test'):
        # 多类模式
        ds = ObjSeekerDataset(split=split, binary_mode=False)
        print(f'[{split}]  samples: {len(ds)}  (num_classes={ds.num_classes})')
        if len(ds) > 0:
            img, lbl, name = ds[0]
            print(f'  img: {img.shape} {img.dtype}  range [{img.min():.2f}, {img.max():.2f}]')
            print(f'  lbl: {lbl.shape} {lbl.dtype}  unique {lbl.unique().tolist()}')
            print(f'  name: {name}')
        # 二分类模式
        ds_bi = ObjSeekerDataset(split=split, binary_mode=True)
        if len(ds_bi) > 0:
            _, lbl_bi, _ = ds_bi[0]
            print(f'  lbl(binary): unique {lbl_bi.unique().tolist()}')
        print()