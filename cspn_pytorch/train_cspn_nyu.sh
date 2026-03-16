#!/bin/bash

# 1. GPU 할당 설정 
# 랩실 서버(NVIDIA GPU)에서 돌릴 때만 주석을 해제하고 사용하세요.
# 맥북 에어에서 로컬 테스트를 할 때는 반드시 주석 처리해야 에러가 나지 않습니다.
# export CUDA_VISIBLE_DEVICES=2

# 2. 실행 환경 변수 정의 (Bash 관례에 따라 모두 대문자로 변경)
DATA_SET="nyudepth"
N_SAMPLE=500
TRAIN_LIST="datalist/nyudepth_hdf5_train.csv"
EVAL_LIST="datalist/nyudepth_hdf5_val.csv"
MODEL="cspn_unet"

BATCH_SIZE_TRAIN=8
NUM_EPOCH_TRAIN=40
BATCH_SIZE_EVAL=1

# 모델 이름은 문자열이므로 쌍따옴표로 감싸는 것이 안전합니다.
MODEL_NAME="nyu_pretrain_cspn_1_net_cp500_bs8_adlr_ep40_8norm"
SAVE_DIR="output/${MODEL_NAME}"
BEST_MODEL_DIR="output/${MODEL_NAME}"

# 3. 출력 디렉토리 미리 생성 (저장 시 폴더가 없어서 터지는 에러 방지)
mkdir -p "$SAVE_DIR"

# 4. 파이썬 학습 스크립트 실행
# 경로명 띄어쓰기 등으로 인한 에러를 막기 위해 변수들을 쌍따옴표("$VAR")로 보호합니다.
python train.py \
  --data_set "$DATA_SET" \
  --n_sample "$N_SAMPLE" \
  --train_list "$TRAIN_LIST" \
  --eval_list "$EVAL_LIST" \
  --model "$MODEL" \
  --batch_size_train "$BATCH_SIZE_TRAIN" \
  --batch_size_eval "$BATCH_SIZE_EVAL" \
  --num_epoch "$NUM_EPOCH_TRAIN" \
  --save_dir "$SAVE_DIR" \
  --best_model_dir "$BEST_MODEL_DIR" \
  -n \
  -p