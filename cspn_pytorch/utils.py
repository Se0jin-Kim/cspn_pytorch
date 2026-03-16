import torch
import math
import os
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt

def evaluate_error(gt_depth, pred_depth):
    """
    정답(Ground Truth)과 예측(Prediction) 간의 각종 에러 지표를 계산합니다.
    (모든 연산을 순수 PyTorch 텐서로 진행하여 속도를 극대화했습니다.)
    """
    # 숫자 안정성을 위한 마스킹 (0.0001보다 큰 유효한 깊이만 취급)
    depth_mask = gt_depth > 0.0001
    
    _pred_depth = pred_depth[depth_mask]
    _gt_depth   = gt_depth[depth_mask]
    n_valid_element = _gt_depth.size(0)

    error = {k: 0.0 for k in ['MSE', 'RMSE', 'ABS_REL', 'LG10', 'MAE', 
                              'DELTA1.02', 'DELTA1.05', 'DELTA1.10', 
                              'DELTA1.25', 'DELTA1.25^2', 'DELTA1.25^3']}

    if n_valid_element > 0:
        diff_mat = torch.abs(_gt_depth - _pred_depth)
        rel_mat = diff_mat / _gt_depth
        
        error['MSE'] = (torch.sum(diff_mat ** 2) / n_valid_element).item()
        error['RMSE'] = math.sqrt(error['MSE'])
        error['MAE'] = (torch.sum(diff_mat) / n_valid_element).item()
        error['ABS_REL'] = (torch.sum(rel_mat) / n_valid_element).item()
        
        y_over_z = _gt_depth / _pred_depth
        z_over_y = _pred_depth / _gt_depth
        max_ratio = torch.max(y_over_z, z_over_y)
        
        # .numpy() 변환 없이 텐서 연산 후 .item()으로 스칼라 값만 추출
        error['DELTA1.02'] = (torch.sum(max_ratio < 1.02) / float(n_valid_element)).item()
        error['DELTA1.05'] = (torch.sum(max_ratio < 1.05) / float(n_valid_element)).item()
        error['DELTA1.10'] = (torch.sum(max_ratio < 1.10) / float(n_valid_element)).item()
        error['DELTA1.25'] = (torch.sum(max_ratio < 1.25) / float(n_valid_element)).item()
        error['DELTA1.25^2'] = (torch.sum(max_ratio < 1.25**2) / float(n_valid_element)).item()
        error['DELTA1.25^3'] = (torch.sum(max_ratio < 1.25**3) / float(n_valid_element)).item()
        
    return error

def avg_error(error_sum, error_step, total_step, batch_size):
    """배치(Batch) 단위의 에러를 누적하여 평균을 냅니다."""
    error_avg = {k: 0.0 for k in error_sum.keys()}
    for item in error_step.keys():
        error_sum[item] += error_step[item] * batch_size
        error_avg[item] = error_sum[item] / float(total_step)
    return error_avg

def print_error(split, epoch, step, loss, error, error_avg, print_out=False):
    """에러를 가독성 좋게 포맷팅하여 출력합니다."""
    format_str = (
        f"{split} ===>\n"
        f"Epoch: {epoch}, step: {step}, loss={loss:.4f}\n"
        f"MSE={error['MSE']:.4f}({error_avg['MSE']:.4f})\tRMSE={error['RMSE']:.4f}({error_avg['RMSE']:.4f})\tMAE={error['MAE']:.4f}({error_avg['MAE']:.4f})\tABS_REL={error['ABS_REL']:.4f}({error_avg['ABS_REL']:.4f})\n"
        f"DELTA1.02={error['DELTA1.02']:.4f}({error_avg['DELTA1.02']:.4f})\tDELTA1.05={error['DELTA1.05']:.4f}({error_avg['DELTA1.05']:.4f})\tDELTA1.10={error['DELTA1.10']:.4f}({error_avg['DELTA1.10']:.4f})\n"
        f"DELTA1.25={error['DELTA1.25']:.4f}({error_avg['DELTA1.25']:.4f})\tDELTA1.25^2={error['DELTA1.25^2']:.4f}({error_avg['DELTA1.25^2']:.4f})\tDELTA1.25^3={error['DELTA1.25^3']:.4f}({error_avg['DELTA1.25^3']:.4f})\n"
    )
    if print_out:
        print(format_str)
    return format_str

def print_single_error(epoch, step, loss, error):
    format_str = (
        f"eval_avg_error ===>\n"
        f"Epoch: {epoch}, step: {step}, loss={loss:.4f}\n"
        f"MSE={error['MSE']:.4f}\tRMSE={error['RMSE']:.4f}\tMAE={error['MAE']:.4f}\tABS_REL={error['ABS_REL']:.4f}\n"
        f"DELTA1.02={error['DELTA1.02']:.4f}\tDELTA1.05={error['DELTA1.05']:.4f}\tDELTA1.10={error['DELTA1.10']:.4f}\n"
        f"DELTA1.25={error['DELTA1.25']:.4f}\tDELTA1.25^2={error['DELTA1.25^2']:.4f}\tDELTA1.25^3={error['DELTA1.25^3']:.4f}\n"
    )
    print(format_str)

def updata_best_model(error_avg, best_RMSE):
    """최고 성능 갱신 여부를 반환합니다."""
    return error_avg['RMSE'] < best_RMSE

def log_file_folder_make_lr(save_dir):
    """안전한 방식으로 로그 파일 및 폴더를 생성합니다."""
    os.makedirs(save_dir, exist_ok=True) # 폴더가 있으면 무시
    header = 'epoch\tlr\tbestModel\tMSE\tRMSE\tMAE\tDELTA1.02\tDELTA1.05\tDELTA1.10\tDELTA1.25\tDELTA1.25^2\tDELTA1.25^3\tABS_REL\n'
    
    # with 구문을 사용하여 파일 누수를 방지
    with open(os.path.join(save_dir, 'log_train.txt'), 'w') as f:
        f.write(header)
    with open(os.path.join(save_dir, 'log_eval.txt'), 'w') as f:
        f.write(header)

def log_result_lr(save_dir, error_avg, epoch, lr, best_model, split):
    """계산된 에러를 로그 파일에 이어 씁니다."""
    format_str = (f"{epoch:.4f}\t{lr:.4f}\t{int(best_model)}\t{error_avg['MSE']:.4f}\t{error_avg['RMSE']:.4f}\t"
                  f"{error_avg['MAE']:.4f}\t{error_avg['DELTA1.02']:.4f}\t{error_avg['DELTA1.05']:.4f}\t"
                  f"{error_avg['DELTA1.10']:.4f}\t{error_avg['DELTA1.25']:.4f}\t{error_avg['DELTA1.25^2']:.4f}\t"
                  f"{error_avg['DELTA1.25^3']:.4f}\t{error_avg['ABS_REL']:.4f}\n")
    
    file_name = 'log_train.txt' if split == 'train' else 'log_eval.txt'
    with open(os.path.join(save_dir, file_name), 'a') as f:
        f.write(format_str)

def un_normalize(tensor):
    """ImageNet 정규화를 역으로 되돌립니다."""
    img_mean = torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1).to(tensor.device)
    img_std = torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1).to(tensor.device)
    # Broadcasting을 이용한 초고속 연산
    return tensor * img_std + img_mean

def save_eval_img(data_set, model_dir, index, input_rgbd, input_rgb, gt_depth, pred_depth):
    """평가된 이미지를 시각화하여 저장합니다."""
    img_save_folder = os.path.join(model_dir, 'eval_result')
    os.makedirs(img_save_folder, exist_ok=True)

    save_name_rgb = os.path.join(img_save_folder, f"{index:05d}_input.png")
    save_name_gt = os.path.join(img_save_folder, f"{index:05d}_gt.png")
    save_name_pred = os.path.join(img_save_folder, f"{index:05d}_pred.png")

    # 모든 변환을 torchvision.transforms.functional(TF)로 통일
    save_rgb = TF.to_pil_image(torch.squeeze(input_rgb, 0))

    if data_set == 'kitti':
        # KITTI는 상대적인 스케일링이 필요할 수 있으나, 일단 원본 로직 유지
        save_gt = TF.to_pil_image(torch.squeeze(gt_depth * 1.0, 0))
        save_pred = TF.to_pil_image(torch.squeeze(pred_depth * 1.0, 0))
        
        save_rgb.save(save_name_rgb)
        save_gt.save(save_name_gt)
        save_pred.save(save_name_pred)

    elif data_set == 'nyudepth':
        save_gt = TF.to_pil_image(torch.squeeze(gt_depth * 25.5, 0))
        save_pred = TF.to_pil_image(torch.squeeze(pred_depth * 25.5, 0))
        
        save_rgb.save(save_name_rgb)
        save_gt.save(save_name_gt)
        save_pred.save(save_name_pred)

def test_eval_error():
    """간단한 에러 계산 로직 테스트"""
    gt_depth = torch.abs(torch.randn(1, 3, 4))
    pred_depth = torch.abs(torch.randn(1, 3, 4))
    eval_result = evaluate_error(gt_depth, pred_depth)
    for item, value in eval_result.items():
        print(f"{item}'s value is: {value:f}")