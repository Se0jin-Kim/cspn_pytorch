"""
Created on Mon Feb  5 16:19:25 2018

@author: norbot
"""

import torch
from collections import OrderedDict

def clean_state_dict(state_dict):
    """
    DataParallel(DP)이나 DistributedDataParallel(DDP)로 학습된 모델의 
    가중치를 불러올 때 이름 앞에 붙는 'module.' 접두사를 안전하게 제거합니다.
    """
    cleaned_dict = OrderedDict()
    for k, v in state_dict.items():
        # 첫 번째 키만 검사하고 break 하던 구버전의 치명적 버그를 수정했습니다.
        # k.startswith()를 사용하여 명확하게 'module.'로 시작하는 키만 잘라냅니다.
        name = k[7:] if k.startswith('module.') else k
        cleaned_dict[name] = v
        
    return cleaned_dict

def update_model(model, pretrained_dict):
    """
    사전 학습된 가중치(pretrained_dict)를 현재 모델에 안전하게 덮어씁니다.
    """
    model_dict = model.state_dict()
    
    # 1. 혹시 모를 'module.' 접두사를 먼저 깔끔하게 제거합니다.
    pretrained_dict = clean_state_dict(pretrained_dict)
    
    # 2. 이름이 일치할 뿐만 아니라, 텐서의 형태(shape)까지 완벽히 일치하는 가중치만 선별합니다.
    # (예전 코드에서는 shape 체크가 없어서 크기가 다른 레이어를 덮어쓰려다 에러가 나곤 했습니다.)
    filtered_dict = {
        k: v for k, v in pretrained_dict.items()
        if k in model_dict and v.size() == model_dict[k].size()
    }
    
    # 3. 모델의 상태 딕셔너리를 업데이트하고 로드합니다.
    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)
    
    # (선택 사항) 로딩이 얼마나 잘 되었는지 확인하기 위한 로그
    print(f"==> 전체 {len(model_dict)}개의 파라미터 중 {len(filtered_dict)}개가 성공적으로 로드되었습니다.")
    
    return model_dict

# 사실 update_conv_spn_model 함수는 기능적으로 위 과정에 완벽히 통합되므로 
# 더 이상 따로 선언해서 쓸 필요가 없습니다.