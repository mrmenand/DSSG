import argparse
import datetime
import logging
import os
import warnings

import torch
from torch.amp import GradScaler, autocast

from models.dssg_proto_refresh import ImCapFusionDAC
from utils.dset_loader import get_dset_loader_imcapda_sfda
from utils.loss import vlm_text_contrastive_loss
from utils.tools import str2bool, AverageMeter, set_random_seed
from utils.utils import build_config, setup_logger, save_last_checkpoint
from utils.val_test import evaluate_and_log

warnings.filterwarnings("ignore")
scaler = GradScaler()


# =========================================================================
# 2. Main Training Loop
# =========================================================================
def train(target_train_loader, target_test_loader, model, optimizer, scheduler, args):
    best_acc = 0

    # acc_zero_shot_clip = evaluate_model(model, target_test_loader, args)[1]
    # acc_zero_shot_clip_msg = f"CLIP Zero-Shot Acc: {round(acc_zero_shot_clip, 2)}"
    # logging.info(acc_zero_shot_clip_msg)

    for global_step in range(args.max_iter):

        model.train()
        optimizer.zero_grad()
        train_loss_total = AverageMeter()

        if global_step % len(target_train_loader) == 0:
            iter_target = iter(target_train_loader)

        input_target, _, caption_tgt = next(iter_target)
        input_target = input_target.to(args.device)

        with autocast("cuda"):
            image_features, blip_text_features, outputs_tgt_clip, outputs_tgt = model(input_target, caption_tgt)
            transfer_loss = model.cmkd(outputs_tgt, outputs_tgt_clip)

            contrastive_loss = vlm_text_contrastive_loss(image_features, blip_text_features)

            pseudo_label = torch.softmax(outputs_tgt_clip, dim=-1)
            max_probs, label_p = torch.max(pseudo_label, dim=-1)

            mask = max_probs.ge(0.9).float()

            sum_mask = mask.sum()
            loss_u = (torch.nn.CrossEntropyLoss(reduction="none")(outputs_tgt, label_p) * mask).sum() / (
                    sum_mask + 1e-8)

            loss = (args.alpha * loss_u + args.beta * contrastive_loss + args.lambda3 * transfer_loss)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        scheduler.step()

        train_loss_total.update(loss.item())

        if (global_step + 1) % (int(args.interval_iter*args.pfrec)) == 0:
            model.refresh_prototype_cache()

        if (global_step + 1) % (args.interval_iter * args.eval_freq) == 0:
            test_acc, best_acc = evaluate_and_log(model=model, target_test_loader=target_test_loader,
                                                  train_loss_total=train_loss_total, global_step=global_step,
                                                  best_acc=best_acc, args=args)

    logging.info(f"Task: {args.tgt_domain[0].upper()} | Last Acc_FC: {test_acc:.2f}% | Best Acc_FC: {best_acc:.2f}%")


# =========================================================================
# 1. Environment & Path Setup
# =========================================================================
def setup_env_and_paths(args, target_train_loader):
    args.defrost()

    args.script_name = os.path.basename(__file__)
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    args.classnames = target_train_loader.dataset.classes
    args.interval_iter = len(target_train_loader)
    args.max_iter = args.max_epoch * len(target_train_loader)

    clip_abbr = args.model_name.replace("/", "")

    time_str = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    args.log_dir = f'logsSaveModel/SFF-DA/{args.datasets}/{clip_abbr}/{args.method}/{args.tgt_domain}/{time_str}'

    setup_logger(args.log_dir)

    logging.info("Training configuration:")
    for arg, value in args.items():
        logging.info(f'{arg}: {value}')

    args.freeze()


# =========================================================================
# 3. Main Entry
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="Multimodel Source-Fully-Free DA ")

    parser.add_argument("--config", type=str, default="configs/office_home.yaml", help="YAML config file path")
    parser.add_argument('--tgt_domain', type=str, default="Real_World", help="Target domain name")
    parser.add_argument('--vlm_text', type=str, default="blip3")
    parser.add_argument('--dssg', type=str2bool, default=True, help="Enable DSSG mode")
    parser.add_argument("--method", type=str, default="DSSG-PAC")
    parser.add_argument('--pfrec', type=float, default="1.0")

    args = build_config(parser)

    set_random_seed(args.seed)

    target_train_loader, target_test_loader = get_dset_loader_imcapda_sfda(args)

    setup_env_and_paths(args, target_train_loader)

    model = ImCapFusionDAC(args).to(args.device)

    optimizer = torch.optim.SGD(model.get_parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay, nesterov=True)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda x: (
            args.lr * (1. + args.lr_gamma * float(x)) ** (-args.lr_decay)))

    train(target_train_loader, target_test_loader, model, optimizer, scheduler, args)
    # save_last_checkpoint(model, args)


if __name__ == "__main__":
    main()
