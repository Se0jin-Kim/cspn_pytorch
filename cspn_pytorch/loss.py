# -*- coding: utf-8 -*-
"""
Created on Sun Feb  4 13:06:56 2018

@author: norbot
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Weighted_L1_Loss(nn.Module):
    """
    유효한 깊이(Depth) 픽셀에 대해서만 L1 손실을 계산하는 클래스
    """
    def __init__(self):
        super(Weighted_L1_Loss, self).__init__()

    def forward(self, pred, label):
        # 1. 유효한 깊이 값(0.0001 초과)에 대한 마스크 생성
        valid_mask = label > 0.0001
        
        # 2. NaN 방지 안전장치 (유효한 픽셀이 아예 없는 경우 0.0 반환)
        # requires_grad=True를 주어 역전파(Backprop) 시 그래프가 끊어지지 않게 합니다.
        if not valid_mask.any():
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
        # 3. PyTorch 내장 C++ 최적화 함수(F.l1_loss)를 사용하여 초고속 계산
        loss = F.l1_loss(pred[valid_mask], label[valid_mask], reduction='mean')
        
        return loss

# 💡 팁: 이전의 eval.py나 train.py 파일에서 'my_loss.Wighted_L1_Loss()' 라고 
# 오타가 난 채로 호출하고 있기 때문에, 코드가 깨지지 않도록 아래처럼 별칭(Alias)을 연결해 둡니다.
Wighted_L1_Loss = Weighted_L1_Loss