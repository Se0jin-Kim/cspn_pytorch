"""
Created on Thu Feb  1 18:07:52 2018

@author: norbot
"""

import os
import torch
import pandas as pd
import numpy as np
import h5py
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision import transforms

class KittiDataset(Dataset):
    def __init__(self, csv_file, root_dir, split, n_sample=500, input_format='img'):
        """
        Args:
            csv_file (string): 어노테이션이 포함된 CSV 파일 경로
            root_dir (string): 이미지가 있는 최상위 디렉토리
            split (string): 'train' 또는 'val'
            n_sample (int): 샘플링할 Sparse Depth 픽셀 수
            input_format (string): 'img' 또는 'hdf5'
        """
        self.rgbd_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.split = split
        self.input_format = input_format
        self.n_sample = n_sample

        # ImageNet 표준 정규화
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.rgbd_frame)

    def __getitem__(self, idx):
        # 1. 파일 읽기 (불필요한 with open() 제거 및 최적화)
        if self.input_format == 'img':
            rgb_name = os.path.join(self.root_dir, self.rgbd_frame.iloc[idx, 0])
            depth_name = os.path.join(self.root_dir, self.rgbd_frame.iloc[idx, 1])
            
            rgb_image = Image.open(rgb_name).convert('RGB')
            depth_image = Image.open(depth_name)
            
        elif self.input_format == 'hdf5':
            file_name = os.path.join(self.root_dir, self.rgbd_frame.iloc[idx, 0])
            rgb_h5, depth_h5 = self.load_h5(file_name)
            
            rgb_image = Image.fromarray(rgb_h5, mode='RGB')
            depth_image = Image.fromarray(depth_h5.astype('float32'), mode='F')
        else:
            raise ValueError("지원하지 않는 input_format 입니다.")

        # 2. 공통 공간 변환 (Spatial Transforms)
        # 기존 커스텀 Crop(10, 1210, 130, 370) -> PIL의 (left, top, right, bottom) 순서로 적용
        crop_box = (10, 130, 1210, 370)
        rgb_image = rgb_image.crop(crop_box)
        depth_image = depth_image.crop(crop_box)

        # 3. 데이터 증강 및 텐서 변환 (Split별 처리)
        if self.split == 'train':
            # Random Rotation
            degree = np.random.uniform(-5.0, 5.0)
            rgb_image = TF.rotate(rgb_image, degree)
            depth_image = TF.rotate(depth_image, degree)

            # Center Crop
            rgb_image = TF.center_crop(rgb_image, (228, 912))
            depth_image = TF.center_crop(depth_image, (228, 912))

            # Color Jitter (RGB에만)
            color_jitter = transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
            rgb_image = color_jitter(rgb_image)

            # Random Horizontal Flip (50%)
            if torch.rand(1).item() < 0.5:
                rgb_image = TF.hflip(rgb_image)
                depth_image = TF.hflip(depth_image)

            # 텐서 변환 및 정규화
            rgb_tensor = TF.to_tensor(rgb_image)
            rgb_tensor = self.normalize(rgb_tensor)

            depth_tensor = TF.to_tensor(depth_image)

            # Random Scaling
            _s = np.random.uniform(1.0, 1.5)
            depth_tensor = depth_tensor / _s

            # Sparse Depth 생성 및 Cat
            sparse_tensor = self.create_sparse_depth(depth_tensor, self.n_sample)
            rgbd_tensor = torch.cat((rgb_tensor, sparse_tensor), dim=0)

            return {'rgbd': rgbd_tensor, 'depth': depth_tensor}

        elif self.split == 'val':
            # Center Crop
            rgb_image = TF.center_crop(rgb_image, (228, 912))
            depth_image = TF.center_crop(depth_image, (228, 912))

            # Raw RGB 보존 (평가용)
            raw_rgb_tensor = TF.to_tensor(rgb_image)

            # 텐서 변환 및 정규화
            rgb_tensor = TF.to_tensor(rgb_image)
            rgb_tensor = self.normalize(rgb_tensor)

            depth_tensor = TF.to_tensor(depth_image)

            # Sparse Depth 생성 및 Cat
            sparse_tensor = self.create_sparse_depth(depth_tensor, self.n_sample)
            rgbd_tensor = torch.cat((rgb_tensor, sparse_tensor), dim=0)

            return {'rgbd': rgbd_tensor, 'depth': depth_tensor, 'raw_rgb': raw_rgb_tensor}

    def create_sparse_depth(self, depth_image, n_sample):
        """
        주어진 깊이 맵에서 지정된 개수(n_sample)만큼의 픽셀만 무작위로 추출하여 희소 깊이 맵을 만듭니다.
        """
        valid_mask = depth_image > 0.0001
        n_valid_pixels = valid_mask.sum().float()

        # 유효한 픽셀이 없는 예외 상황 처리
        if n_valid_pixels == 0:
            return torch.zeros_like(depth_image)

        # 샘플링 확률 계산 (안전성을 위해 최대값 1.0으로 클리핑)
        prob = float(n_sample) / n_valid_pixels
        prob = torch.clamp(prob, max=1.0)

        # Bernoulli 분포를 이용한 초고속 마스킹
        random_mask = torch.bernoulli(torch.full_like(depth_image, prob.item()))
        sparse_depth = depth_image * random_mask
        
        return sparse_depth

    def load_h5(self, h5_filename):
        """HDF5 파일을 안전하게 열고 닫습니다."""
        with h5py.File(h5_filename, 'r') as f:
            rgb = f['rgb'][:].transpose(1, 2, 0)
            depth = f['depth'][:]
        return rgb, depth
