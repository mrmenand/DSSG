import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder


class ImageFolderWithIndex(ImageFolder):
    def __getitem__(self, index: int):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (sample, target, index) where target is class_index of the target class.
        """
        # 调用父类的 __getitem__ 获取图像和标签
        sample, target = super().__getitem__(index)
        # 返回图像、标签和索引
        return sample, target, index


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise ValueError('Boolean value expected.')


class LambdaSheduler(nn.Module):
    def __init__(self, gamma=1.0, max_iter=1000, **kwargs):
        super(LambdaSheduler, self).__init__()
        self.gamma = gamma
        self.max_iter = max_iter
        self.curr_iter = 0

    def lamb(self):
        p = self.curr_iter / self.max_iter
        lamb = 2. / (1. + np.exp(-self.gamma * p)) - 1
        return lamb

    def step(self):
        self.curr_iter = min(self.curr_iter + 1, self.max_iter)


def save_model(model, args):
    base_network = copy.deepcopy(model.clip_model)
    task_head = copy.deepcopy(model.classifier_layer)

    path = os.path.join(args.log_dir, f"best.pt")

    torch.save({'backbone_state_dict': base_network.state_dict(), 'head_state_dict': task_head.state_dict(), },
        path)


def load_checkpoint(model, checkpoint_dir, args):
    model = model.cpu()
    checkpoints = torch.load(checkpoint_dir, map_location="cpu")
    model.clip_model.load_state_dict(checkpoints["backbone_state_dict"])
    model.classifier_layer.load_state_dict(checkpoints["head_state_dict"])
    return model.to(args.device)


def set_random_seed(seed=0):
    # seed setting
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MomentumSoftmax:
    def __init__(self, num_class, m=1):
        self.softmax_vector = torch.zeros(num_class).detach() + 1.0 / num_class
        self.m = m
        self.num = m

    def update(self, mean_softmax, num=1):
        self.softmax_vector = ((self.softmax_vector * self.num) + mean_softmax * num) / (self.num + num)
        self.num += num

    def reset(self):
        # print(self.softmax_vector)
        self.num = self.m


def cnt_batch_pseudo_accuracy(preds_label, label_target):
    return round((torch.sum(preds_label == label_target).item() / label_target.size(0)) * 100,
        1) if label_target.numel() > 0 else 0
