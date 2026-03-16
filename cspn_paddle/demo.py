'''
    CSPN module demo
'''

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np

class CSPN(nn.Module):
    def __init__(self, dim_num, feat_chan, prop_kernel, prop_step):
        super(CSPN, self).__init__()
        self.dim_num = dim_num
        self.feat_chan = feat_chan
        self.prop_kernel = prop_kernel
        self.prop_step = prop_step
        # 맥북 환경(MPS) 또는 CPU 설정
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def affinity_propagate(self, feat, guidance):
        """
        순수 PyTorch로 구현한 Affinity Propagation (2D 기준)
        guidance: (B, K*K-1, H, W) - 주변 8개 픽셀과의 연관도
        feat: (B, 1, H, W)
        """
        B, C, H, W = feat.shape
        # 주변 8개 방향 정의 (3x3 커널 기준)
        # 상, 하, 좌, 우, 대각선 4개 방향
        pad = self.prop_kernel // 2
        feat_pad = F.pad(feat, (pad, pad, pad, pad), mode='constant', value=0)
        
        # 3x3 영역에서 중심을 제외한 8개 이웃 텐서 추출
        neighbors = []
        for i in range(3):
            for j in range(3):
                if i == 1 and j == 1: continue # 자기 자신 제외
                neighbors.append(feat_pad[:, :, i:i+H, j:j+W])
        
        neighbor_tensor = torch.stack(neighbors, dim=1) # (B, 8, 1, H, W)
        guidance = guidance.unsqueeze(2) # (B, 8, 1, H, W)
        
        # CSPN 핵심 연산: 주변 픽셀 * Affinity의 합
        # (실제 논문에서는 자기 자신과의 가중치도 고려하지만, 여기서는 원본 로직을 따름)
        out = torch.sum(neighbor_tensor * guidance, dim=1)
        return out

    def cspn(self, guide, feat):
        # 1. 가중치 정규화 (Absolute 및 Sum Normalization)
        guide = torch.abs(guide)
        guide_num = guide.shape[1] // feat.shape[1] # 채널당 이웃 수 (예: 8)
        
        cspn_feats = []
        for i in range(feat.shape[1]): # 각 채널별로 처리
            slice_feat = feat[:, i:i+1, :, :]
            slice_guide = guide[:, i*guide_num:(i+1)*guide_num, :, :]
            
            # Normalization: 주변 8개 가중치의 합이 1이 되도록 설정
            normalizer = torch.sum(slice_guide, dim=1, keepdim=True)
            slice_guide = slice_guide / (normalizer + 1e-8)
            
            # 2. Propagation Step 반복
            for _ in range(self.prop_step):
                slice_feat = self.affinity_propagate(slice_feat, slice_guide)
            
            cspn_feats.append(slice_feat)
            
        return torch.cat(cspn_feats, dim=1)

    def demo(self, batch_size=3, iter_num=20, map_shape=(64, 128)):
        print(f"==> Running on device: {self.device}")
        
        # 입력 텐서 크기 설정
        guide_chan = (self.prop_kernel ** self.dim_num - 1) * self.feat_chan
        guide = torch.randn(batch_size, guide_chan, *map_shape).to(self.device)
        feat = torch.randn(batch_size, self.feat_chan, *map_shape).to(self.device)
        feat.requires_grad = True # stop_gradient=False 대응

        # 모델 실행 (CSPN은 별도의 파라미터가 없으므로 nn.Module 구조만 활용)
        optimizer = optim.Adam([feat], lr=0.01)

        for i in range(iter_num):
            optimizer.zero_grad()
            
            output_feat = self.cspn(guide, feat)
            loss = torch.mean(output_feat) # 데모용 Loss
            
            loss.backward()
            optimizer.step()
            
            print(f'iter={i:02}  loss={loss.item():.4f}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimNum', type=int, choices=[2], default=2, help='2D만 지원하도록 간소화')
    parser.add_argument('--featChan', type=int, default=1)
    parser.add_argument('--propKernel', type=int, default=3)
    parser.add_argument('--propStep', type=int, default=12) # 맥북 속도를 위해 조금 줄임
    args = parser.parse_args()

    module = CSPN(dim_num=args.dimNum, feat_chan=args.featChan,
                  prop_kernel=args.propKernel, prop_step=args.propStep)
    module.demo()