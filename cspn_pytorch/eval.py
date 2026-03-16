"""
Created on Fri Feb  2 19:16:42 2018

@ author:  Xinjing Cheng
@ email : chengxinjing@baidu.com
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn

# 현재 디렉토리 모듈 임포트
import utils
import loss as my_loss

parser = argparse.ArgumentParser(description='PyTorch Sparse To Dense Evaluation (Modernized)')

# Data & Model Parameters
parser.add_argument('--n_sample', default=200, type=int, help='sampled sparse point number')
parser.add_argument('--data_set', default='nyudepth', type=str, choices=['nyudepth', 'kitti'], help='train dataset')
parser.add_argument('--model', default='base_model', type=str, help='model for net')

# Optimizer Parameters (평가 스크립트에서는 사실 안 쓰지만 구색 맞추기용)
parser.add_argument('--lr', default=0.01, type=float, help='learning rate')
parser.add_argument('--momentum', default=0.9, type=float, help='sgd momentum')
parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay (L2 penalty)')
parser.add_argument('--dampening', default=0.0, type=float, help='dampening for momentum')
parser.add_argument('--nesterov', '-n', action='store_true', help='enables Nesterov momentum')

# Network Parameters
parser.add_argument('--cspn_step', default=24, type=int, help='steps of propagation')
parser.add_argument('--cspn_norm_type', default='8sum', type=str, choices=['8sum', '8sum_abs'], help='norm type of cspn')
parser.add_argument('--batch_size_eval', default=1, type=int, help='batch size for eval')

# Directory Parameters
parser.add_argument('--save_dir', default='result/base_line', type=str, help='result save directory')
parser.add_argument('--best_model_dir', default='result/base_line', type=str, help='best model load directory')
parser.add_argument('--eval_list', default='datalist/nyudepth_hdf5_val.csv', type=str, help='eval data list')
parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
parser.add_argument('--pretrain', '-p', action='store_true', help='load pretrained resnet model')

args = parser.parse_args()

# ==========================================
# 1. 디바이스 설정 (MacBook MPS 지원)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 
                     ('mps' if torch.backends.mps.is_available() else 'cpu'))
print(f"==> Using device: {device}")

# ==========================================
# 2. 동적 모듈 임포트
# ==========================================
sys.path.append("./models")
import update_model

if args.model == 'cspn_unet':
    if args.data_set == 'nyudepth':
        print("==> evaluating model with cspn and unet on nyudepth")
        import torch_resnet_cspn_nyu as model_arch
    elif args.data_set == 'kitti':
        print("==> evaluating model with cspn and unet on kitti")
        import torch_resnet_cspn_kitti as model_arch
else:
    import torch_resnet as model_arch

cspn_config = {'step': args.cspn_step, 'norm_type': args.cspn_norm_type}

# ==========================================
# 3. 데이터 로더 준비
# ==========================================
print(f"==> Preparing data for {args.data_set}..")

if args.data_set == 'nyudepth':
    import eval_nyu_dataset_loader as dataset_loader
    valset = dataset_loader.NyuDepthDataset(csv_file=args.eval_list,
                                            root_dir='.',
                                            split='val',
                                            n_sample=args.n_sample,
                                            input_format='hdf5')
elif args.data_set == 'kitti':
    import eval_kitti_dataset_loader as dataset_loader
    valset = dataset_loader.KittiDataset(csv_file=args.eval_list,
                                         root_dir='.',
                                         split='val',
                                         n_sample=args.n_sample,
                                         input_format='hdf5')

valloader = torch.utils.data.DataLoader(valset,
                                        batch_size=args.batch_size_eval,
                                        shuffle=False,
                                        num_workers=4,
                                        pin_memory=(device.type == 'cuda'), # GPU일 때만 True
                                        drop_last=False)

# ==========================================
# 4. 모델 빌드 및 가중치 로드
# ==========================================
print('==> Building model..')

if args.data_set == 'nyudepth':
    net = model_arch.resnet50(cspn_config=cspn_config)
elif args.data_set == 'kitti':
    net = model_arch.resnet18(cspn_config=cspn_config)

if args.resume or True: # 원본 로직 유지 (항상 가중치를 불러옴)
    print('==> Resuming from best model..')
    best_model_path = os.path.join(args.best_model_dir, 'best_model.pth')
    assert os.path.isfile(best_model_path), f'Error: no checkpoint found at {best_model_path}'
    
    # 맵스(MPS)나 CPU 환경에서도 가중치를 문제없이 불러오도록 map_location 설정
    checkpoint = torch.load(best_model_path, map_location=device)
    
    # 아까 수정한 update_model.py의 함수 사용
    update_model.update_model(net, checkpoint)

net = net.to(device)

if device.type == 'cuda' and torch.cuda.device_count() > 1:
    net = nn.DataParallel(net)
    cudnn.benchmark = True

criterion = my_loss.Wighted_L1_Loss().to(device)

# 평가만 하므로 옵티마이저는 사실상 불필요하지만 에러 방지용으로 남겨둠
optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum,
                      weight_decay=args.weight_decay, nesterov=args.nesterov, dampening=args.dampening)

# ==========================================
# 5. 평가(Evaluation) 함수
# ==========================================
def val(epoch):
    net.eval()
    total_step_val = 0
    
    error_sum_val = {k: 0 for k in ['MSE', 'RMSE', 'ABS_REL', 'LG10', 'MAE', 'DELTA1.02', 'DELTA1.05', 'DELTA1.10', 'DELTA1.25', 'DELTA1.25^2', 'DELTA1.25^3']}
    error_avg = {k: 0 for k in ['MSE', 'RMSE', 'ABS_REL', 'LG10', 'MAE', 'DELTA1.02', 'DELTA1.05', 'DELTA1.10', 'DELTA1.25', 'DELTA1.25^2', 'DELTA1.25^3']}
    
    # 평가 시에는 메모리 누수를 막기 위해 무조건 no_grad() 적용
    with torch.no_grad():
        for batch_idx, sample in enumerate(valloader):
            inputs, targets, raw_rgb = sample['rgbd'], sample['depth'], sample['raw_rgb']
            
            # 텐서를 디바이스로 이동
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            
            # .data 속성 대신 최신 .detach().cpu() 사용
            targets_cpu = targets.detach().cpu()
            outputs_cpu = outputs.detach().cpu()
            loss_cpu = loss.item() # Loss는 보통 스칼라값이므로 .item()으로 추출

            # 에러 계산 (utils 모듈의 로직에 의존)
            error_result = utils.evaluate_error(gt_depth=targets_cpu, pred_depth=outputs_cpu)

            total_step_val += args.batch_size_eval
            error_avg = utils.avg_error(error_sum_val, error_result, total_step_val, args.batch_size_eval)
            
            utils.print_error('eval_result: step(average)', epoch, batch_idx, loss_cpu, error_result, error_avg)
            utils.save_eval_img(args.data_set, args.best_model_dir, batch_idx,
                                inputs.detach().cpu(), raw_rgb, targets_cpu, outputs_cpu)

    utils.print_single_error(epoch, batch_idx, loss_cpu, error_avg)

if __name__ == '__main__':
    val(0)