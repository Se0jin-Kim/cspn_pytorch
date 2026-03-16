#!/bin/bash

# 1. GPU 할당 설정 (맥북에서는 주석 처리, 랩실 서버에서는 주석 해제)
# export CUDA_VISIBLE_DEVICES=1

# 2. 실행 환경 변수 정의 (관례에 따라 대문자 사용)
DATA_SET="nyudepth"
N_SAMPLE=500
EVAL_LIST="datalist/nyudepth_hdf5_val.csv"
MODEL="cspn_unet"
BATCH_SIZE_EVAL=1

# 3. 모델 경로 및 정규화 타입 설정
# 양수 어피니티(positive affinity)용 설정이 필요하다면 아래 주석을 해제하고 교체하세요.
# BEST_MODEL_DIR="output/nyu_pretrain_cspn_1_net_cp500_bs8_adlr_ep40"
# CSPN_NORM_TYPE="8sum_abs"

BEST_MODEL_DIR="output/nyu_pretrain_cspn_1_net_cp500_bs8_adlr_ep40_8norm"
CSPN_NORM_TYPE="8sum"

# 4. 파이썬 평가 스크립트 실행 (변수들을 쌍따옴표로 보호)
python eval.py \
  --data_set "$DATA_SET" \
  --n_sample "$N_SAMPLE" \
  --eval_list "$EVAL_LIST" \
  --model "$MODEL" \
  --batch_size_eval "$BATCH_SIZE_EVAL" \
  --best_model_dir "$BEST_MODEL_DIR" \
  --cspn_norm_type "$CSPN_NORM_TYPE" \
  -n \
  -r