import logging
import os
import sys

from yacs.config import CfgNode as CN


# =========================================================================
# 1. System & Configuration Utilities
# =========================================================================


def setup_logger(log_dir):
    """
    Configure the logger to output to both console and file with timestamps.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'training.log')

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Clear existing handlers to prevent duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # File Handler
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def build_config(parser):
    """
    Build configuration by merging YAML base, explicit Argparse CLI arguments,
    and implicit dynamic CLI arguments via YACS.
    """
    cli_args, unknown_args = parser.parse_known_args()

    args = CN()
    args.set_new_allowed(True)

    # 1. Base Configuration (YAML)
    if hasattr(cli_args, 'config') and cli_args.config:
        args.merge_from_file(cli_args.config)

    # 2. Explicit Overwrite (Argparse defined)
    for key, value in vars(cli_args).items():
        if value is not None:
            args[key] = value

    # 3. Implicit Overwrite (Dynamic CLI arguments, e.g., --lambda1 1.5)
    if unknown_args:
        yacs_opts = []
        for opt in unknown_args:
            if opt.startswith('--'):
                yacs_opts.append(opt[2:])
            else:
                yacs_opts.append(opt)

        args.merge_from_list(yacs_opts)

    return args


import math


def lr_scheduler_warmup_cosine(optimizer, iter_num, max_iter, warmup_iter=0, min_lr_ratio=0.01, ):
    """
    Warmup + cosine learning rate scheduler.

    注意：
        1. 每个 param group 必须有 initial_lr。
        2. scheduler 每一步都基于 initial_lr 计算当前 lr。
        3. 不要用当前 pg["lr"] 当 base_lr，否则 lr 会被重复衰减。
    """

    if max_iter <= 0:
        return optimizer

    for pg in optimizer.param_groups:
        if "initial_lr" not in pg:
            pg["initial_lr"] = pg["lr"]

        base_lr = pg["initial_lr"]
        min_lr = base_lr * min_lr_ratio

        if warmup_iter > 0 and iter_num < warmup_iter:
            lr = base_lr * float(iter_num + 1) / float(warmup_iter)
        else:
            progress = float(iter_num - warmup_iter) / float(max(1, max_iter - warmup_iter))
            progress = min(max(progress, 0.0), 1.0)

            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))

        pg["lr"] = lr

    return optimizer


def op_copy(optimizer):
    """
    Store the initial learning rate in the optimizer parameters.
    """
    for pg in optimizer.param_groups:
        pg["lr0"] = pg["lr"]
    return optimizer


import os
import torch


@torch.no_grad()
def save_last_checkpoint(model, args):
    model.refresh_prototype_cache()

    os.makedirs(args.log_dir, exist_ok=True)

    path = os.path.join(args.log_dir, "last.pt")

    torch.save({
        "backbone_state_dict": model.clip_model.state_dict(),
        "head_state_dict": model.classifier_layer.state_dict(),
        "classnames": list(args.classnames),
    }, path)

    logging.info(f"Saved last checkpoint: {path}")


@torch.no_grad()
def save_last_checkpoint_dssg(model, args):

    os.makedirs(args.log_dir, exist_ok=True)

    path = os.path.join(args.log_dir, "last.pt")

    torch.save({
        "backbone_state_dict": model.clip_model.state_dict(),
        "head_state_dict": model.classifier_layer.state_dict(),
        "classnames": list(args.classnames),
    }, path)

    logging.info(f"Saved last checkpoint: {path}")