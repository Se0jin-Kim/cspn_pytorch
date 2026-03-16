"""
@author: Xinjing Cheng & Peng Wang

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Affinity_Propagate(nn.Module):
    def __init__(self, prop_time, prop_kernel=3, norm_type='8sum'):
        """
        Inputs:
            prop_time: CSPN 전파 횟수 (스텝 수)
            prop_kernel: 커널 크기 (현재 3x3만 지원)
            norm_type: '8sum' 또는 '8sum_abs'
        """
        super(Affinity_Propagate, self).__init__()
        self.prop_time = prop_time
        self.prop_kernel = prop_kernel
        self.norm_type = norm_type
        
        assert prop_kernel == 3, '이 버전은 8-neighborhood (3x3 - 1)만 지원합니다.'
        assert norm_type in ['8sum', '8sum_abs']

        self.in_feature = 1
        self.out_feature = 1

    def forward(self, guidance, blur_depth, sparse_depth=None):
        # 1. Affinity 정규화
        gate_wb, gate_sum = self.affinity_normalization(guidance)
        
        raw_depth_input = blur_depth
        result_depth = blur_depth

        if sparse_depth is not None:
            sparse_mask = (sparse_depth > 0).float() # .sign() 보다 명시적이고 안전한 처리

        # 2. 지정된 횟수만큼 Propagation 수행
        for i in range(self.prop_time):
            # 8방향으로 패딩 및 시프트된 깊이 맵 생성 -> (B, 8, 1, H+2, W+2)
            shifted_depths = self.pad_blur_depth(result_depth) 
            
            # 8방향 텐서와 가중치를 곱하고 채널(dim=1) 기준으로 합산 (기존의 무거운 Conv3d 대체)
            neighbor_weighted_sum = torch.sum(gate_wb * shifted_depths, dim=1, keepdim=True)
            
            # 차원 축소 및 패딩된 외곽선 잘라내기
            neighbor_weighted_sum = neighbor_weighted_sum.squeeze(1)
            neighbor_weighted_sum = neighbor_weighted_sum[:, :, 1:-1, 1:-1]
            result_depth = neighbor_weighted_sum

            # 원본 노드와 이웃 노드 간의 밸런스 조정
            if '8sum' in self.norm_type:
                result_depth = (1.0 - gate_sum) * raw_depth_input + result_depth
            else:
                raise ValueError(f'알 수 없는 norm_type: {self.norm_type}')

            # 희소 깊이 맵(Sparse Depth)이 있다면 해당 픽셀의 원본 값 유지
            if sparse_depth is not None:
                result_depth = (1.0 - sparse_mask) * result_depth + sparse_mask * raw_depth_input

        return result_depth

    def affinity_normalization(self, guidance):
        if 'abs' in self.norm_type:
            guidance = torch.abs(guidance)

        # 8개의 채널을 각각 쪼개기 (기존의 narrow 연산을 모던하게 변경)
        gates = torch.chunk(guidance, 8, dim=1)

        # 주변 8방향에 대응하는 패딩 세팅 (left, right, top, bottom)
        pads = [
            (0, 2, 0, 2), (1, 1, 0, 2), (2, 0, 0, 2), # Top (Left, Center, Right)
            (0, 2, 1, 1),               (2, 0, 1, 1), # Center (Left, Right)
            (0, 2, 2, 0), (1, 1, 2, 0), (2, 0, 2, 0)  # Bottom (Left, Center, Right)
        ]

        # 각 방향별로 패딩 적용 후 차원(dim=1)을 추가하여 병합
        gate_wb_list = [F.pad(g, p).unsqueeze(1) for g, p in zip(gates, pads)]
        gate_wb = torch.cat(gate_wb_list, dim=1) # (B, 8, 1, H+2, W+2)

        # 정규화 (Zero Division 방지를 위해 아주 작은 값 1e-8 추가)
        gate_wb_abs = torch.abs(gate_wb)
        abs_weight = torch.sum(gate_wb_abs, dim=1, keepdim=True) 
        
        gate_wb = gate_wb / (abs_weight + 1e-8)
        gate_sum = torch.sum(gate_wb, dim=1, keepdim=True)

        gate_sum = gate_sum.squeeze(1)[:, :, 1:-1, 1:-1]

        return gate_wb, gate_sum

    def pad_blur_depth(self, blur_depth):
        # affinity_normalization과 동일한 8방향 패딩 로직 적용
        pads = [
            (0, 2, 0, 2), (1, 1, 0, 2), (2, 0, 0, 2),
            (0, 2, 1, 1),               (2, 0, 1, 1),
            (0, 2, 2, 0), (1, 1, 2, 0), (2, 0, 2, 0)
        ]
        
        shifted_depths = [F.pad(blur_depth, p).unsqueeze(1) for p in pads]
        return torch.cat(shifted_depths, dim=1)

    def normalize_gate(self, guidance):
        # 구버전 torch.div, torch.add 대신 직관적인 연산자 사용
        g1, g2 = torch.chunk(guidance[:, :2, :, :], 2, dim=1)
        elesum = torch.abs(g1) + torch.abs(g2) + 1e-8
        return g1 / elesum, g2 / elesum

    def max_of_4_tensor(self, *tensors):
        """4개의 텐서 중 최대값을 구하는 함수 (모던 방식)"""
        stacked = torch.stack(tensors[:4], dim=0)
        return torch.max(stacked, dim=0)[0]

    def max_of_8_tensor(self, *tensors):
        """8개의 텐서 중 최대값을 구하는 함수 (모던 방식)"""
        stacked = torch.stack(tensors[:8], dim=0)
        return torch.max(stacked, dim=0)[0]