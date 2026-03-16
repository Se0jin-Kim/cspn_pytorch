import numpy as np
import warnings
from torch.optim.optimizer import Optimizer
import math

# 기존의 길고 복잡했던 커스텀 클래스 대신 파이토치 공식 모듈을 사용합니다.
from torch.optim.lr_scheduler import ReduceLROnPlateau