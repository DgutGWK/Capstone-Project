# kits19 2D 数据集处理脚本
# 把 rawdata/kits19/data 里的 .nii.gz转换成 PyTorch 能直接训练的 (image, mask) 2D 样本

import os
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset

# 定义 KiTS19 2D 数据集类
class KiTS19_2D_Dataset(Dataset):
    def __init__(self, data_root, mode="train", wl=40, ww=400, val_split=0.2, seed=42):
        """
        初始化 KiTS19 2D 数据集

        参数:
            data_root (str): 数据集根目录，包含 case_xxxxx 目录
            mode (str): 数据集模式，可选 "train", "val", "test"
            wl (int): 窗位 (window level)
            ww (int): 窗宽 (window width)
            val_split (float): 验证集比例
            seed (int): 随机种子
        """
        assert mode in ["train", "val"]

        self.data_root = data_root
        self.mode = mode
        self.wl = wl
        self.ww = ww
        self.val_split = val_split
        self.seed = seed

        self.samples = [] # 存储 (case_path, slice_idx) 样本
        self._collect_samples()

    def _collect_samples(self):
        """收集所有 2D 切片样本的路径和索引"""
        case_names = sorted(os.listdir(self.data_root))

        # 固定随机种子
        np.random.seed(self.seed)

        # 随机打乱病例
        case_names_shuffled = np.random.permutation(case_names)

        # 划分训练集和验证集
        split_idx = int(len(case_names_shuffled) * (1 - self.val_split))

        if self.mode == "train":
            selected_cases = case_names_shuffled[:split_idx]
        else:
            selected_cases = case_names_shuffled[split_idx:]

        for case in selected_cases:
            case_path = os.path.join(self.data_root, case)
            if not os.path.isdir(case_path):
                continue

            img_path = os.path.join(case_path, "imaging.nii.gz")
            mask_path = os.path.join(case_path, "segmentation.nii.gz")

            if not os.path.exists(img_path) or not os.path.exists(mask_path):
                continue

            mask_volume = nib.load(mask_path).get_fdata()
            depth = mask_volume.shape[0]

            for slice_idx in range(depth):
                mask_slice = mask_volume[slice_idx]

                if self.mode == "train":
                    if np.sum(mask_slice) > 0:  # 只要存在 1（kidney）或 2（tumor）就保留
                        self.samples.append((img_path, mask_path, slice_idx))
                else:
                    self.samples.append((img_path, mask_path, slice_idx))

    def _window_transform(self, image):
        """应用窗位窗宽变换"""
        low = self.wl - (self.ww / 2)
        high = self.wl + (self.ww / 2)
        image = np.clip(image, low, high)
        image = (image - low) / (high - low)  # 归一化到 [0, 1]
        return image
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, mask_path, slice_idx = self.samples[idx]

        volume = nib.load(img_path).get_fdata()
        mask_volume = nib.load(mask_path).get_fdata()

        image_slice = volume[slice_idx]
        mask_slice = mask_volume[slice_idx]

        # CT 预处理 
        image_slice = self._window_transform(image_slice)
        image_slice = image_slice.astype(np.float32)

        # 转 Tensor
        image_tensor = torch.from_numpy(image_slice).float().unsqueeze(0)  # (1, H, W)
        mask_tensor = torch.from_numpy(mask_slice).long()  # (H, W)

        return image_tensor, mask_tensor