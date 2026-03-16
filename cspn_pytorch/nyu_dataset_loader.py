#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Feb  1 18:07:52 2018

@author: norbot
"""

import os
import torch
import pandas as pd
import numpy as np
import h5py
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision import transforms

# ImageNet 통계값 유지
imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class NyuDepthDataset(Dataset):
    def __init__(self, csv_file, root_dir, split, n_sample=200, input_format='img'):
        self.rgbd_frame = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.split = split
        self.input_format = input_format
        self.n_sample = n_sample
        self.normalize = transforms.Normalize(mean=imagenet_mean.tolist(),
                                              std=imagenet_std.tolist())

    def __len__(self):
        return len(self.rgbd_frame)

    def __getitem__(self, idx):
        # 1. 파일 안전하게 읽기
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

        # 2. 증강 및 변환 (TF 사용)
        if self.split == 'train':
            _s = np.random.uniform(1.0, 1.5)
            s = int(240 * _s) # np.int 오류 수정
            degree = np.random.uniform(-5.0, 5.0)

            rgb_image = TF.resize(rgb_image, s, interpolation=Image.BILINEAR)
            depth_image = TF.resize(depth_image, s, interpolation=Image.NEAREST)

            rgb_image = TF.rotate(rgb_image, degree)
            depth_image = TF.rotate(depth_image, degree)

            color_jitter = transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
            rgb_image = color_jitter(rgb_image)

            rgb_image = TF.center_crop(rgb_image, (228, 304))
            depth_image = TF.center_crop(depth_image, (228, 304))

            if torch.rand(1).item() < 0.5:
                rgb_image = TF.hflip(rgb_image)
                depth_image = TF.hflip(depth_image)

            rgb_tensor = TF.to_tensor(rgb_image)
            rgb_tensor = self.normalize(rgb_tensor)

            depth_tensor = TF.to_tensor(depth_image)
            depth_tensor = depth_tensor / _s

            sparse_tensor = self.create_sparse_depth(depth_tensor, self.n_sample)
            rgbd_tensor = torch.cat((rgb_tensor, sparse_tensor), dim=0)

        elif self.split == 'val':
            rgb_image = TF.resize(rgb_image, 240, interpolation=Image.BILINEAR)
            depth_image = TF.resize(depth_image, 240, interpolation=Image.NEAREST)

            rgb_image = TF.center_crop(rgb_image, (228, 304))
            depth_image = TF.center_crop(depth_image, (228, 304))

            rgb_tensor = TF.to_tensor(rgb_image)
            rgb_tensor = self.normalize(rgb_tensor)

            depth_tensor = TF.to_tensor(depth_image)

            sparse_tensor = self.create_sparse_depth(depth_tensor, self.n_sample)
            rgbd_tensor = torch.cat((rgb_tensor, sparse_tensor), dim=0)

        return {'rgbd': rgbd_tensor, 'depth': depth_tensor}

    def create_sparse_depth(self, depth_image, n_sample):
        """유효 픽셀 기준으로 샘플링 확률 계산 (수정됨)"""
        valid_mask = depth_image > 0.0001
        n_valid_pixels = valid_mask.sum().float()

        if n_valid_pixels == 0:
            return torch.zeros_like(depth_image)

        prob = float(n_sample) / n_valid_pixels
        prob = torch.clamp(prob, max=1.0)

        random_mask = torch.bernoulli(torch.full_like(depth_image, prob.item()))
        return depth_image * random_mask

    def load_h5(self, h5_filename):
        with h5py.File(h5_filename, 'r') as f:
            rgb = f['rgb'][:].transpose(1, 2, 0)
            depth = f['depth'][:]
        return rgb, depth

# ==========================================
# 테스트 및 시각화 도구 모음
# ==========================================

def show_img(image):
    plt.imshow(image)

def test_imgread():
    """데이터 로더 전처리 및 시각화 테스트 (최신 API 적용)"""
    csv_path = 'data/nyudepth_hdf5/nyudepth_hdf5_val.csv'
    if not os.path.exists(csv_path):
        print(f"테스트용 CSV 파일이 없습니다: {csv_path}")
        return

    nyudepth_dataset = NyuDepthDataset(csv_file=csv_path,
                                       root_dir='.',
                                       split='val',
                                       n_sample=500,
                                       input_format='hdf5')
    
    plt.figure(figsize=(15, 10))
    for i in range(min(4, len(nyudepth_dataset))):
        sample = nyudepth_dataset[i]
        
        rgb_tensor = sample['rgbd'][0:3, :, :]
        depth_tensor = sample['depth']
        sparse_depth_tensor = sample['rgbd'][3, :, :].unsqueeze(0)
        
        # TF를 사용하여 안전하게 PIL 이미지로 변환 및 정규화(가시성 확보)
        rgb_pil = TF.to_pil_image(rgb_tensor)
        depth_pil = TF.to_pil_image(depth_tensor / (depth_tensor.max() + 1e-5))
        sparse_depth_pil = TF.to_pil_image(sparse_depth_tensor / (sparse_depth_tensor.max() + 1e-5))
        
        # torch.sign()의 음수 발생 문제를 방지하기 위해 (tensor > 0).float() 사용
        depth_mask_pil = TF.to_pil_image((depth_tensor > 0.0001).float())
        sparse_mask_pil = TF.to_pil_image((sparse_depth_tensor > 0.0001).float())

        ax = plt.subplot(5, 4, i + 1)
        ax.axis('off')
        show_img(rgb_pil)
        
        ax = plt.subplot(5, 4, i + 5)
        ax.axis('off')
        show_img(depth_pil)
        
        ax = plt.subplot(5, 4, i + 9)
        ax.axis('off')
        show_img(depth_mask_pil)
        
        ax = plt.subplot(5, 4, i + 13)
        ax.axis('off')
        show_img(sparse_depth_pil)

        ax = plt.subplot(5, 4, i + 17)
        ax.axis('off')
        show_img(sparse_mask_pil)
        
        if i == 0:
            # 첫 번째 이미지만 저장
            sparse_mask_pil.save('sparse_depth.png')
            print("sparse_depth.png 저장 완료!")

    plt.tight_layout()
    plt.show()

# 테스트 코드를 실행하고 싶다면 주석을 해제하세요.
# test_imgread()