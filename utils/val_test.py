import torch
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from utils.tools import AverageMeter




def test_acc_imcapfusionda(model, target_test_loader, args):
    model.eval()
    test_loss = AverageMeter()
    criterion = torch.nn.CrossEntropyLoss()
    first_test = True

    with torch.no_grad():
        # for data, target, blip_caption in  tqdm(iterable=target_test_loader, desc="Testing", position=0, leave=True,
        #                          dynamic_ncols=False):
        for  data, target, blip_caption  in target_test_loader:

            data, target = data.to(args.device), target.to(args.device)
            _, _, output_clip, output_fc = model(data, blip_caption)

            loss = criterion(output_fc, target)
            test_loss.update(loss.item())

            pred_fc = torch.max(output_fc, 1)[1]
            pred_clip = torch.max(output_clip, 1)[1]

            if first_test:
                all_pred_fc = pred_fc
                all_pred_clip = pred_clip
                all_label = target
                first_test = False
            else:
                all_pred_fc = torch.cat((all_pred_fc, pred_fc), 0)
                all_pred_clip = torch.cat((all_pred_clip, pred_clip), 0)
                all_label = torch.cat((all_label, target), 0)

    acc_fc = torch.sum(torch.squeeze(all_pred_fc).float() == all_label) / float(all_label.size()[0]) * 100
    acc_clip = torch.sum(torch.squeeze(all_pred_clip).float() == all_label) / float(all_label.size()[0]) * 100

    return acc_fc, acc_clip, test_loss.avg





def test_acc_imcapfusionda_visda(model, target_test_loader, args):
    model.eval()
    test_loss = AverageMeter()
    criterion = torch.nn.CrossEntropyLoss()
    first_test = True

    with torch.no_grad():
        # for data, target, blip_caption in target_test_loader:
        for data, target, blip_caption  in tqdm(iterable=target_test_loader, desc="Testing", position=0, leave=True,
                                 dynamic_ncols=False):

            data, target = data.to(args.device), target.to(args.device)
            _, _, output_clip, output_fc = model(data, blip_caption)

            loss = criterion(output_fc, target)
            test_loss.update(loss.item())

            pred_fc = torch.max(output_fc, 1)[1]
            pred_clip = torch.max(output_clip, 1)[1]

            if first_test:
                all_pred_fc = pred_fc
                all_pred_clip = pred_clip
                all_label = target
                first_test = False
            else:
                all_pred_fc = torch.cat((all_pred_fc, pred_fc), 0)
                all_pred_clip = torch.cat((all_pred_clip, pred_clip), 0)
                all_label = torch.cat((all_label, target), 0)

    acc_blanced = metrics.balanced_accuracy_score(all_label.cpu().numpy(),
                                                  torch.squeeze(all_pred_fc).float().cpu().numpy()) * 100
    cm = metrics.confusion_matrix(all_label.cpu().numpy(),
                                  torch.squeeze(all_pred_fc).float().cpu().numpy())
    per_classes_acc = list(((cm.diagonal() / cm.sum(1)) * 100).round(2))
    per_classes_acc = list(map(str, per_classes_acc))
    per_classes_acc = ', '.join(per_classes_acc)

    acc_clip = torch.sum(torch.squeeze(all_pred_clip).float() == all_label) / float(all_label.size()[0]) * 100

    return acc_blanced,acc_clip, per_classes_acc, test_loss.avg


import logging
import torch
from sklearn import metrics
from sklearn.metrics import confusion_matrix
from tqdm import tqdm
from utils.tools import AverageMeter


def evaluate_model(model, target_test_loader, args):


    model.eval()
    test_loss = AverageMeter()
    criterion = torch.nn.CrossEntropyLoss()

    all_pred_fc, all_pred_clip, all_labels = [], [], []
    is_visda = 'visda' in args.datasets

    loop_iter = tqdm(target_test_loader, desc="Testing", leave=False) if is_visda else target_test_loader

    with torch.no_grad():
        for data, target, blip_caption in loop_iter:
            data, target = data.to(args.device), target.to(args.device)
            _, _, output_clip, output_fc = model(data, blip_caption)

            loss = criterion(output_fc, target)
            test_loss.update(loss.item())

            all_pred_fc.append(output_fc.argmax(dim=1).cpu())
            all_pred_clip.append(output_clip.argmax(dim=1).cpu())
            all_labels.append(target.cpu())

    all_pred_fc = torch.cat(all_pred_fc, dim=0)
    all_pred_clip = torch.cat(all_pred_clip, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    if is_visda:
        # Calculate Mean Class Accuracy (MCA) for VisDA evaluation balance
        acc_fc = metrics.balanced_accuracy_score(all_labels.numpy(), all_pred_fc.numpy()) * 100
        acc_clip = metrics.balanced_accuracy_score(all_labels.numpy(), all_pred_clip.numpy()) * 100
        cm = confusion_matrix(all_labels.numpy(), all_pred_fc.numpy())
        per_class = (cm.diagonal() / cm.sum(axis=1) * 100).round(2)
        per_class_str = ", ".join(map(str, per_class))
    else:
        # Standard global accuracy for other datasets
        acc_fc = (all_pred_fc == all_labels).float().mean().item() * 100
        acc_clip = (all_pred_clip == all_labels).float().mean().item() * 100
        per_class_str = None

    return acc_fc, acc_clip, test_loss.avg, per_class_str


def evaluate_and_log(model, target_test_loader, train_loss_total, global_step, best_acc, args):
    rng_state = get_rng_state()

    acc_fc, acc_clip, test_loss, per_class_str = evaluate_model(model, target_test_loader, args)

    set_rng_state(rng_state)

    if best_acc < acc_fc:
        best_acc = acc_fc

    current_epoch = (global_step + 1) // args.interval_iter

    # Log standard aligned performance metrics
    info = (f"Task: {args.tgt_domain[0].upper()} | Epoch [{current_epoch:02d}/{args.max_epoch:02d}] | "
            f"Acc_FC: {acc_fc:.2f}% | Acc_CLIP: {acc_clip:.2f}% | "
            f"Loss(Tot/Te): {train_loss_total.avg:.2f}/{test_loss:.2f}")
    logging.info(info)

    if per_class_str:
        logging.info(f"Target Per-class Acc: [{per_class_str}]")

    return acc_fc, best_acc


import random
import numpy as np
import torch


def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])