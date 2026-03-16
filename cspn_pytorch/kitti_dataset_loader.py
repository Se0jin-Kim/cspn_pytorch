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

# ImageNet 통계값은 원본 보존
imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

class KittiDataset(Dataset):
    def __init__(self, csv_file, root_dir, split, n_sample=500, input_format='img'):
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
        # 1. 파일 읽기 (안전한 로드)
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

        # 2. 공통 크롭 (KITTI 특화)
        crop_box = (10, 130, 1210, 370)
        rgb_image = rgb_image.crop(crop_box)
        depth_image = depth_image.crop(crop_box)

        # 3. 데이터 증강 및 변환
        if self.split == 'train':
            degree = np.random.uniform(-5.0, 5.0)
            rgb_image = TF.rotate(rgb_image, degree)
            depth_image = TF.rotate(depth_image, degree)

            rgb_image = TF.center_crop(rgb_image, (228, 912))
            depth_image = TF.center_crop(depth_image, (228, 912))

            color_jitter = transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4)
            rgb_image = color_jitter(rgb_image)

            if torch.rand(1).item() < 0.5:
                rgb_image = TF.hflip(rgb_image)
                depth_image = TF.hflip(depth_image)

            rgb_tensor = TF.to_tensor(rgb_image)
            rgb_tensor = self.normalize(rgb_tensor)

            depth_tensor = TF.to_tensor(depth_image)
            _s = np.random.uniform(1.0, 1.5)
            depth_tensor = depth_tensor / _s

            sparse_tensor = self.create_sparse_depth(depth_tensor, self.n_sample)
            rgbd_tensor = torch.cat((rgb_tensor, sparse_tensor), dim=0)

        elif self.split == 'val':
            rgb_image = TF.center_crop(rgb_image, (228, 912))
            depth_image = TF.center_crop(depth_image, (228, 912))

            rgb_tensor = TF.to_tensor(rgb_image)
            rgb_tensor = self.normalize(rgb_tensor)

            depth_tensor = TF.to_tensor(depth_image)
            sparse_tensor = self.create_sparse_depth(depth_tensor, self.n_sample)
            rgbd_tensor = torch.cat((rgb_tensor, sparse_tensor), dim=0)

        return {'rgbd': rgbd_tensor, 'depth': depth_tensor}

    def create_sparse_depth(self, depth_image, n_sample):
        valid_mask = depth_image > 0.0001
        n_valid_pixels = valid_mask.sum().float()

        if n_valid_pixels == 0:
            return torch.zeros_like(depth_image)

        prob = float(n_sample) / n_valid_pixels
        prob = torch.clamp(prob, max=1.0) # 에러 방지용 클리핑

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
    """Show image"""
    plt.imshow(image)

def test_load_h5():
    """HDF5 로더 단독 테스트 (최신화 완료)"""
    def load_h5_internal(h5_filename):
        with h5py.File(h5_filename, 'r') as f:
            rgb = f['rgb'][:].transpose(1, 2, 0)
            depth = f['depth'][:]
        return rgb, depth
    
    file_name = './data/kitti_hdf5/val/11/00466-R.h5'
    if not os.path.exists(file_name):
        print(f"테스트용 파일이 없습니다: {file_name}")
        return

    rgb_h5, depth_h5 = load_h5_internal(file_name)   
    
    rgb_image = Image.fromarray(rgb_h5, mode='RGB')
    depth_image = Image.fromarray(depth_h5.astype('uint16'), mode='I;16') # L 대신 16비트 이미지 규격 사용
    print("HDF5 로드 테스트 성공!")

def test_imgread():
    """데이터 로더 전처리 및 시각화 테스트 (최신 API 적용)"""
    csv_path = 'data/kitti_hdf5/kitti_hdf5_train.csv'
    if not os.path.exists(csv_path):
         print(f"테스트용 CSV 파일이 없습니다: {csv_path}")
         return

    kitti_dataset = KittiDataset(csv_file=csv_path,
                                 root_dir='.',
                                 split='train',
                                 n_sample=500,
                                 input_format='hdf5')
    
    # 시각화 저장 폴더 자동 생성
    os.makedirs('tmp', exist_ok=True)
    
    plt.figure(figsize=(15, 10))
    for i in range(min(4, len(kitti_dataset))): # 최대 4장만 테스트
        sample = kitti_dataset[i]
        
        # 텐서를 PIL 이미지로 변환 (역정규화는 생략된 상태이므로 색상이 이상할 수 있음)
        rgb_tensor = sample['rgbd'][0:3, :, :]
        depth_tensor = sample['depth']
        sparse_depth_tensor = sample['rgbd'][3, :, :].unsqueeze(0)
        
        rgb_pil = TF.to_pil_image(rgb_tensor)
        depth_pil = TF.to_pil_image(depth_tensor / depth_tensor.max()) # 시각화를 위한 스케일링
        sparse_depth_pil = TF.to_pil_image(sparse_depth_tensor / (sparse_depth_tensor.max() + 1e-5))
        
        # 안전한 마스크 생성 (0보다 크면 1, 아니면 0)
        depth_mask_pil = TF.to_pil_image((depth_tensor > 0.0001).float())
        sparse_mask_pil = TF.to_pil_image((sparse_depth_tensor > 0.0001).float())

        # 이미지 저장 테스트
        if i == 0:
            depth_pil.save("tmp/pil_save_kitti_depth.png")
            rgb_pil.save("tmp/pil_save_kitti_rgb.png")
            print("tmp/ 폴더에 테스트 이미지 저장 완료!")

        # Matplotlib 시각화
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
        
    plt.tight_layout()
    plt.show()

# 테스트 코드를 실행하고 싶다면 아래 주석을 해제하세요.
# test_load_h5()
# test_imgread()