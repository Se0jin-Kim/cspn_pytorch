"""
Created on Thu Feb  1 19:31:56 2018
@ author:  Xinjing Cheng
@ email : chengxinjing@baidu.com
"""

"""
Updated for Modern PyTorch (1.x ~ 2.x)
"""

import torch
import numpy as np
from PIL import Image
import collections.abc as collections_abc
import torchvision.transforms.functional as TF
from torchvision import transforms

Compose = transforms.Compose
ToTensor = transforms.ToTensor
ToPILImage = transforms.ToPILImage

class Un_Normalize(object):
    """Normalize된 텐서를 원래대로 되돌립니다."""
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).view(-1, 1, 1)

    def __call__(self, tensor):
        # 최신 Broadcasting을 활용하여 for문 없이 초고속으로 연산합니다.
        return tensor * self.std.to(tensor.device) + self.mean.to(tensor.device)

    def __repr__(self):
        return f"{self.__class__.__name__}(mean={self.mean.flatten().tolist()}, std={self.std.flatten().tolist()})"

class ColorNormalize(object):
    """RGB 이미지를 정규화합니다."""
    def __init__(self, mean, std):
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __call__(self, input_image):
        return self.normalize(input_image)

class DepthNormalize(object):
    """Depth 맵을 정규화합니다 (1채널)."""
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, input_depth):
        # Numpy든 Tensor든 상관없이 작동하도록 범용 연산 사용
        return (input_depth - self.mean) / self.std

# ==========================================
# 2. Custom Crop & Resize Transforms
# ==========================================

class Crop(object):
    """이미지의 특정 좌표를 잘라냅니다."""
    def __init__(self, left, right, up, down): # 'dowm' 오타 수정
        self.left = left
        self.right = right
        self.up = up
        self.down = down

    def __call__(self, img):
        return img.crop((self.left, self.up, self.right, self.down))

    def __repr__(self):
        return f"{self.__class__.__name__}(left={self.left}, right={self.right}, up={self.up}, down={self.down})"

class Resize(object):
    """지정된 크기로 이미지를 리사이즈합니다."""
    def __init__(self, size, interpolation=Image.BILINEAR):
        assert isinstance(size, int) or (isinstance(size, collections_abc.Iterable) and len(size) == 2)
        self.size = size
        self.interpolation = interpolation

    def __call__(self, img):
        # torchvision.transforms.functional을 사용하여 안전하게 리사이즈
        if isinstance(self.size, int):
            return TF.resize(img, self.size, interpolation=self.interpolation)
        else:
            # 원본 코드의 (w, h) 역전 로직 반영
            return TF.resize(img, self.size[::-1], interpolation=self.interpolation)

class Scale(object):
    """Resize와 유사하지만 내부적으로 scikit-image를 사용하던 것을 torchvision으로 통일했습니다."""
    def __init__(self, size, interpolation=Image.BICUBIC):
        self.size = size
        self.interpolation = interpolation

    def __call__(self, img):
        return TF.resize(img, self.size, interpolation=self.interpolation)

class CenterCropRectangle(object):
    """중앙을 기준으로 직사각형 크기만큼 잘라냅니다."""
    def __init__(self, height, width):
        self.size = (height, width)

    def __call__(self, img):
        # 복잡한 Numpy 슬라이싱 대신 PyTorch 공식 CenterCrop 사용
        return TF.center_crop(img, self.size)

# ==========================================
# 3. Co-Transforms (RGB와 Depth를 동시에 증강)
# ==========================================

class RandomHorizontalFlip_rgbd(object):
    """RGB 이미지와 Depth 맵을 동일한 확률로 좌우 반전합니다."""
    def __call__(self, img, depth):
        # 50% 확률로 둘 다 뒤집기
        if torch.rand(1) < 0.5:
            img = TF.hflip(img)
            depth = TF.hflip(depth)
        return img, depth

    def __repr__(self):
        return self.__class__.__name__ + '()'

class Rotation(object):
    """이미지를 회전시킵니다."""
    def __init__(self, degrees, resample=False, expand=False, center=None):
        self.degrees = degrees
        self.resample = resample
        self.expand = expand
        self.center = center

    def __call__(self, img):
        return TF.rotate(img, self.degrees, interpolation=self.resample, 
                         expand=self.expand, center=self.center)

    def __repr__(self):
        return f"{self.__class__.__name__}(degrees={self.degrees})"