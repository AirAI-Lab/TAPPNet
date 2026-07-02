# coding:utf-8
import os
import torch
from torch.utils.data.dataset import Dataset
import numpy as np
from PIL import Image
import cv2
import glob
from collections import deque



def prepare_data_path(dataset_path):
    filenames = os.listdir(dataset_path)
    data_dir = dataset_path
    data = glob.glob(os.path.join(data_dir, "*.bmp"))
    data.extend(glob.glob(os.path.join(data_dir, "*.tif")))
    data.extend(glob.glob(os.path.join(data_dir, "*.tiff")))
    data.extend(glob.glob((os.path.join(data_dir, "*.jpg"))))
    data.extend(glob.glob((os.path.join(data_dir, "*.png"))))
    data.sort()
    filenames.sort()
    return data, filenames


class ObjSeekerDataset(Dataset):
    def __init__(self, split, ir_path=None, vi_path=None, cache_size=0, binary_mode=False):
        super(ObjSeekerDataset, self).__init__()
        assert split in ['train', 'val', 'test'], 'split must be "train"|"val"|"test"'

        self.split = split
        self.binary_mode = binary_mode
        # 缓存过大时会导致CPU内存不足，默认关闭
        self.cache_size = max(0, int(cache_size))
        self.cache = {} if self.cache_size > 0 else None
        self.cache_order = deque() if self.cache_size > 0 else None
        self.target_size = (640, 480)  # (width, height)
        self.class_names = ["crack"]
        # ---- 新增：支持二分类模式 ----
        if self.binary_mode:
            self.class_colors = np.array([[0, 0, 0], [0, 255, 0]], dtype=np.uint8)
        else:
            self.class_colors = np.array([
                [0, 255, 0],
                [255, 255, 0],
                [100, 255, 100],
                [0, 0, 255],
                [255, 165, 0],
            ], dtype=np.uint8)

        if split == 'train':
            data_dir_vis_img = 'D:/BaiduNetdiskDownload/Crack/train/Visible'
            data_dir_ir_img = 'D:/BaiduNetdiskDownload/Crack/train/Infrared'
            data_dir_label_img = 'D:/BaiduNetdiskDownload/Crack/train/Label'
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis_img)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir_img)
            self.filepath_label, self.filenames_label = prepare_data_path(data_dir_label_img)
            self.length = min(len(self.filenames_vis), len(self.filenames_ir), len(self.filenames_label))
        elif split == 'val':
            data_dir_vis_img = 'D:/BaiduNetdiskDownload/Crack/val/Visible'
            data_dir_ir_img = 'D:/BaiduNetdiskDownload/Crack/val/Infrared'
            data_dir_label_img = 'D:/BaiduNetdiskDownload/Crack/val/Label'
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis_img)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir_img)
            self.filepath_label, self.filenames_label = prepare_data_path(data_dir_label_img)
            self.length = min(len(self.filenames_vis), len(self.filenames_ir), len(self.filenames_label))
        elif split == 'test':
            data_dir_vis_img = 'D:/BaiduNetdiskDownload/Crack/test/Visible'
            data_dir_ir_img = 'D:/BaiduNetdiskDownload/Crack/test/Infrared'
            data_dir_label_img = 'D:/BaiduNetdiskDownload/Crack/test/Label'
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis_img)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir_img)
            self.filepath_label, self.filenames_label = prepare_data_path(data_dir_label_img)
            self.length = min(len(self.filenames_vis), len(self.filenames_ir), len(self.filenames_label))


    def _resize_image(self, image):
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)

    def _resize_label(self, label):
        return cv2.resize(label, self.target_size, interpolation=cv2.INTER_NEAREST)

    def _color_to_index(self, label):
        """Convert RGB label to class index map. Unrecognized colors -> 0 (background)."""
        h, w, _ = label.shape
        mapped = np.zeros((h, w), dtype=np.uint8)
        if self.binary_mode:
            # 二分类：任何不是纯黑(0,0,0)的像素都标记为前景(1)
            non_black = ~np.all(label == 0, axis=-1)
            mapped[non_black] = 1
            return mapped
        for idx, color in enumerate(self.class_colors):
            mask = np.all(label == color, axis=-1)
            mapped[mask] = idx + 1
        return mapped

    def _normalize_label(self, label, label_img=None):
        """将标签统一为有效类别索引，避免越界标签触发CUDA断言。"""
        if self.binary_mode:
            # 二分类模式：严格保证只有 0 和 1
            if label.ndim == 3:
                label = np.mean(label[..., :3], axis=-1) # 转灰度
            
            # 任何非 0 像素都映射为 1
            mapped = np.zeros_like(label, dtype=np.uint8)
            mapped[label > 0] = 1
            return mapped

        if label.ndim == 3:
            if label.shape[2] >= 3:
                label_rgb = label[..., :3]
                mapped = self._color_to_index(label_rgb)
                if np.all(mapped == 0):
                    mapped = self._color_to_index(label_rgb[..., ::-1])
                if np.all(mapped == 0) and label_img is not None:
                    label = np.array(label_img.convert('P'))
                else:
                    label = mapped
            else:
                label = label[..., 0]

        # 保持为较小dtype，避免无谓的内存占用
        if label.dtype != np.uint8:
            label = label.astype(np.uint8, copy=False)

        # 超出类别范围的值统一视为背景
        max_class = len(self.class_colors)
        if np.any(label > max_class):
            label = label.copy()
            label[label > max_class] = 0

        return label

    def _load_item(self, index):
        if self.cache is not None and index in self.cache:
            return self.cache[index]

        vis_path = self.filepath_vis[index]
        ir_path = self.filepath_ir[index]
        label_path = self.filepath_label[index]

        # 延迟加载图像数据
        image_vis = np.array(Image.open(vis_path).convert('RGB'))
        image_ir = np.array(Image.open(ir_path).convert('L'))
        label_img = Image.open(label_path)
        label = np.array(label_img)
        image_vis = self._resize_image(image_vis)
        image_ir = self._resize_image(image_ir)
        label = self._resize_label(label)
        label = self._normalize_label(label, label_img=label_img)

        if image_ir.ndim == 2:
            image_ir = np.expand_dims(image_ir, axis=-1)

        # 转换和归一化
        image_fusion = np.concatenate([image_vis, image_ir], axis=-1).astype(np.float32)
        image_fusion = image_fusion.transpose((2, 0, 1)) / 255.0
        name = self.filenames_vis[index]

        # 不立即转换为tensor，保留numpy数组
        item = (image_fusion, label, name)
        if self.cache is not None:
            if len(self.cache_order) >= self.cache_size:
                old_idx = self.cache_order.popleft()
                self.cache.pop(old_idx, None)
            self.cache[index] = item
            self.cache_order.append(index)
        return item


    def __getitem__(self, index):
        # 获取数据时进行懒加载
        item = self._load_item(index)
        # 只在返回时转换为tensor
        image_fusion, label, name = item
        return (
            torch.from_numpy(image_fusion),
            torch.from_numpy(label).long(),
            name,
        )

    def __len__(self):
        return self.length