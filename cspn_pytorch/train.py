import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.optim.lr_scheduler import ReduceLROnPlateau # 공식 스케줄러 도입

import os
import sys
import argparse
from tqdm import tqdm

import utils
import loss as my_loss

parser = argparse.ArgumentParser(description='PyTorch Sparse To Dense Training (Modernized)')

# Data & Optimizer & Network Parameters (기존과 동일하게 유지)
parser.add_argument('--n_sample', default=200, type=int, help='sampled sparse point number')
parser.add_argument('--data_set', default='nyudepth', type=str, choices=['nyudepth', 'kitti'])
parser.add_argument('--lr', default=0.01, type=float)
parser.add_argument('--momentum', default=0.9, type=float)
parser.add_argument('--weight_decay', default=1e-4, type=float)
parser.add_argument('--dampening', default=0.0, type=float)
parser.add_argument('--nesterov', '-n', action='store_true')
parser.add_argument('--num_epoch', default=40, type=int)
parser.add_argument('--cspn_step', default=24, type=int)
parser.add_argument('--cspn_norm_type', default='8sum', type=str)
parser.add_argument('--batch_size_train', default=8, type=int)
parser.add_argument('--batch_size_eval', default=1, type=int)

# Directory Parameters
parser.add_argument('--save_dir', default='result/base_line', type=str)
parser.add_argument('--best_model_dir', default='result/base_line', type=str)
parser.add_argument('--train_list', default='data/nyudepth_hdf5/nyudepth_hdf5_train.csv', type=str)
parser.add_argument('--eval_list', default='data/nyudepth_hdf5/nyudepth_hdf5_val.csv', type=str)
parser.add_argument('--model', default='base_model', type=str)
parser.add_argument('--resume', '-r', action='store_true')
parser.add_argument('--pretrain', '-p', action='store_true')

args = parser.parse_args()

# ==========================================
# 1. 디바이스 자동 설정 (MacBook / GPU / CPU 완벽 지원)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 
                     ('mps' if torch.backends.mps.is_available() else 'cpu'))
print(f"==> Using device: {device}")

# ==========================================
# 2. 동적 모듈 임포트 및 초기 설정
# ==========================================
sys.path.append("./models")
import update_model

if args.model == 'cspn_unet':
    if args.data_set == 'nyudepth':
        import torch_resnet_cspn_nyu as model_arch
    elif args.data_set == 'kitti':
        import torch_resnet_cspn_kitti as model_arch
else:
    import torch_resnet as model_arch

cspn_config = {'step': args.cspn_step, 'norm_type': args.cspn_norm_type}
best_rmse = float('inf') # sys.maxsize 대신 파이썬 표준 방식 사용

# ==========================================
# 3. 데이터 로더 준비
# ==========================================
print(f"==> Preparing data for {args.data_set}..")

if args.data_set == 'nyudepth':
    import nyu_dataset_loader as dataset_loader
elif args.data_set == 'kitti':
    import kitti_dataset_loader as dataset_loader

trainset = dataset_loader.NyuDepthDataset(csv_file=args.train_list, root_dir='.', split='train', n_sample=args.n_sample, input_format='hdf5') if args.data_set == 'nyudepth' else dataset_loader.KittiDataset(csv_file=args.train_list, root_dir='.', split='train', n_sample=args.n_sample, input_format='hdf5')
valset = dataset_loader.NyuDepthDataset(csv_file=args.eval_list, root_dir='.', split='val', n_sample=args.n_sample, input_format='hdf5') if args.data_set == 'nyudepth' else dataset_loader.KittiDataset(csv_file=args.eval_list, root_dir='.', split='val', n_sample=args.n_sample, input_format='hdf5')

trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size_train, shuffle=True, num_workers=4, pin_memory=(device.type == 'cuda'), drop_last=True)
valloader = torch.utils.data.DataLoader(valset, batch_size=args.batch_size_eval, shuffle=(args.data_set == 'kitti'), num_workers=4, pin_memory=(device.type == 'cuda'), drop_last=True)

# ==========================================
# 4. 모델 빌드 및 체크포인트 로드
# ==========================================
print('==> Prepare results folder and files...')
os.makedirs(args.save_dir, exist_ok=True) # 폴더가 없으면 에러가 나므로 안전망 추가
utils.log_file_folder_make_lr(args.save_dir)

print('==> Building model..')
net = model_arch.resnet50(pretrained=args.pretrain, cspn_config=cspn_config) if args.data_set == 'nyudepth' else model_arch.resnet18(pretrained=args.pretrain, cspn_config=cspn_config)

if args.resume:
    print('==> Resuming from best model..')
    best_model_path = os.path.join(args.best_model_dir, 'best_model.pth')
    assert os.path.isfile(best_model_path), f'Error: checkpoint not found at {best_model_path}'
    checkpoint = torch.load(best_model_path, map_location=device)
    update_model.update_model(net, checkpoint) # 최신화된 update_model 사용

net = net.to(device)

if device.type == 'cuda' and torch.cuda.device_count() > 1:
    net = nn.DataParallel(net)
    cudnn.benchmark = True

criterion = my_loss.Weighted_L1_Loss().to(device) # 오타 수정된 Loss 클래스 이름 사용

optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum,
                      weight_decay=args.weight_decay, nesterov=args.nesterov, dampening=args.dampening)

# 커스텀 모듈 대신 공식 ReduceLROnPlateau 사용
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3, verbose=True) 

# ==========================================
# 5. Training Loop
# ==========================================
def train(epoch):
    net.train()
    train_loss = 0.0
    total_step_train = 0
    
    error_sum_train = {k: 0 for k in ['MSE', 'RMSE', 'ABS_REL', 'LG10', 'MAE', 'DELTA1.02', 'DELTA1.05', 'DELTA1.10', 'DELTA1.25', 'DELTA1.25^2', 'DELTA1.25^3']}

    tbar = tqdm(trainloader, desc=f"Train Epoch {epoch}")
    for batch_idx, sample in enumerate(tbar):
        inputs, targets = sample['rgbd'].to(device), sample['depth'].to(device)
        
        optimizer.zero_grad()
        
        # 주의: Train 모드에서는 절대 no_grad()를 쓰면 안 됩니다!
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        tbar.set_description(f"Train Epoch: {epoch}, loss={train_loss / (batch_idx + 1):.4f}")

        # 에러 계산을 위해 CPU로 이동 (.data 속성 제거)
        targets_cpu, outputs_cpu = targets.detach().cpu(), outputs.detach().cpu()
        error_result = utils.evaluate_error(gt_depth=targets_cpu, pred_depth=outputs_cpu)
        
        total_step_train += args.batch_size_train
        error_avg = utils.avg_error(error_sum_train, error_result, total_step_train, args.batch_size_train)
        
        if batch_idx % 500 == 0:
            utils.print_error('training_result: step(average)', epoch, batch_idx, loss.item(), error_result, error_avg, print_out=True)

    current_lr = optimizer.param_groups[0]['lr']
    utils.log_result_lr(args.save_dir, error_avg, epoch, current_lr, False, 'train')

    # 매 에포크마다 모델 저장
    torch.save(net.state_dict(), os.path.join(args.save_dir, f"epoch_{epoch:02d}.pth"))

# ==========================================
# 6. Validation Loop
# ==========================================
def val(epoch):
    global best_rmse
    is_best_model = False
    net.eval()
    eval_loss = 0.0
    total_step_val = 0
    
    error_sum_val = {k: 0 for k in ['MSE', 'RMSE', 'ABS_REL', 'LG10', 'MAE', 'DELTA1.02', 'DELTA1.05', 'DELTA1.10', 'DELTA1.25', 'DELTA1.25^2', 'DELTA1.25^3']}

    tbar = tqdm(valloader, desc=f"Val Epoch {epoch}")
    
    # 평가 모드에서는 메모리를 위해 계산 그래프를 끊어줍니다.
    with torch.no_grad():
        for batch_idx, sample in enumerate(tbar):
            inputs, targets = sample['rgbd'].to(device), sample['depth'].to(device)
            
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            
            eval_loss += loss.item()
            tbar.set_description(f"Val Epoch: {epoch}, loss={eval_loss / (batch_idx + 1):.4f}")

            targets_cpu, outputs_cpu = targets.detach().cpu(), outputs.detach().cpu()
            error_result = utils.evaluate_error(gt_depth=targets_cpu, pred_depth=outputs_cpu)
            
            total_step_val += args.batch_size_eval
            error_avg = utils.avg_error(error_sum_val, error_result, total_step_val, args.batch_size_eval)

    utils.print_error('eval_result: step(average)', epoch, batch_idx, loss.item(), error_result, error_avg, print_out=True)

    # Best 모델 갱신 (유틸 함수에 의존)
    if utils.updata_best_model(error_avg, best_rmse):
        is_best_model = True
        best_rmse = error_avg['RMSE']

    current_lr = optimizer.param_groups[0]['lr']
    utils.log_result_lr(args.save_dir, error_avg, epoch, current_lr, is_best_model, 'eval')

    if is_best_model:
        print(f'==> saving best model at epoch {epoch}')
        torch.save(net.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))

    # 파이토치 공식 스케줄러 업데이트 (에러 지표 중 MAE를 기준으로 사용)
    scheduler.step(error_avg['MAE'])


def train_val():
    for epoch in range(0, args.num_epoch):
        train(epoch)
        val(epoch)

if __name__ == '__main__':
    train_val()