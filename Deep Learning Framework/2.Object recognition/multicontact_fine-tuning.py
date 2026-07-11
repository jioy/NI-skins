# -*- coding: utf-8 -*-
"""
Multi-contact Fine-tuning
=========================
**Author**: `zhibin Li`__
# python multicontact_fine-tuning.py

"""
# ========================= Standard Run Notes =========================
# Script role: Fine-tune object recognition model for multi-contact
#              (multi-label) classification and evaluate threshold metrics.
# Quick run: python multicontact_fine-tuning.py
# Optional args:
#   --seed <int>                Random seed for reproducibility.
#   --train_log_dir <path>      Directory for checkpoints and logs.
#   --compress_q <int>          Compression factor, 0 means no compression.
#   --seen_data_path <path>     Seen object dataset root path.
#   --unseen_data_path <path>   Multi-contact dataset root path.
#   --seen_num_classes <int>    Number of seen classes (default 10).
#   --finetune_epochs <int>     Fine-tuning epochs (default 10).
#   --finetune_lr <float>       Fine-tuning learning rate (default 1e-4).
#   --multicontact_label_ids <str> Comma-separated multicontact label ids (default "4,8").
# =====================================================================
import torch
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
from torch.autograd import Variable
import torch.autograd as autograd
import torch.nn.functional as F
import torchvision
import time
import random
import math
import argparse
from torch.optim import lr_scheduler
import argparse
from tqdm import tqdm
import os
from tensorboardX import SummaryWriter
from torch.utils.data import Dataset, ConcatDataset

from dataset import dataload
import model.Models as Models

from sklearn.metrics import davies_bouldin_score


from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=123123)
parser.add_argument('--train_log_dir', type=str, default='./result')
parser.add_argument('--compress_q', type=int, default=2001)
parser.add_argument('--seen_data_path', type=str, default=r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data')
parser.add_argument('--unseen_data_path', type=str, default=r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Multi-contact/')
parser.add_argument('--seen_num_classes', type=int, default=10)
parser.add_argument('--finetune_epochs', type=int, default=10)
parser.add_argument('--finetune_lr', type=float, default=1e-4)
parser.add_argument('--multicontact_label_ids', type=str, default='4,8')
args = parser.parse_args()

log_path = os.path.join(args.train_log_dir, "log")
write = SummaryWriter(log_dir=log_path)  # log file


def setup_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class LabelRemapDataset(Dataset):
    def __init__(self, base_dataset, source_min_label=0, target_start_label=0):
        self.base_dataset = base_dataset
        self.source_min_label = source_min_label
        self.target_start_label = target_start_label

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        sensor, label = self.base_dataset[index]
        remapped_label = (label - self.source_min_label) + self.target_start_label
        return sensor, remapped_label


class SingleLabelToMultiHotDataset(Dataset):
    def __init__(self, base_dataset, num_classes):
        self.base_dataset = base_dataset
        self.num_classes = num_classes

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        sensor, label = self.base_dataset[index]
        label_idx = int(label.item()) if hasattr(label, 'item') else int(label)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        if 0 <= label_idx < self.num_classes:
            target[label_idx] = 1.0
        return sensor, target


class FixedMultiHotDataset(Dataset):
    def __init__(self, base_dataset, num_classes, positive_indices):
        self.base_dataset = base_dataset
        self.num_classes = num_classes
        self.positive_indices = positive_indices

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        sensor, _ = self.base_dataset[index]
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for idx in self.positive_indices:
            target[idx] = 1.0
        return sensor, target


def compute_micro_prf(y_true, y_pred):
    tp = np.logical_and(y_pred == 1, y_true == 1).sum()
    fp = np.logical_and(y_pred == 1, y_true == 0).sum()
    fn = np.logical_and(y_pred == 0, y_true == 1).sum()

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    return precision, recall, f1


def build_data_parallel_net(num_classes, ngpu, device):
    net = Models.CNN_3D_Lite(num_classes=num_classes).to(device)
    net = nn.DataParallel(net, list(range(ngpu)))
    return net


# ------------------------- Main Entry -------------------------
if __name__ == "__main__":
    setup_seed(args.seed)

    """
    ====================================
    0、Training parameters
    """
    # Number of workers for dataloader
    workers = 10

    # Batch size during training
    batch_size = 20  # 10

    # Number of GPUs available. Use 0 for CPU mode.
    ngpu = 4

    # Number of training epochs
    num_epochs = 3

    # Learning rate for optimizers
    lr = 0.001

    # Beta1 hyperparam for Adam optimizers
    beta1 = 0.5

    # Compress factor
    Compress_Q = args.compress_q

    """
    ====================================
    1、Load data
    """

    """
    ====================================
    1、Load data
    """
    seen_dataset = dataload.Object_Dataset(args.seen_data_path, Compress_Q=Compress_Q)
    unseen_raw_dataset = dataload.Object_Dataset(args.unseen_data_path, Compress_Q=Compress_Q)

    unseen_labels_raw = np.array([item['senor_lable'] for item in unseen_raw_dataset.frame_paths], dtype=np.int64)
    unseen_source_min = int(unseen_labels_raw.min())
    unseen_source_max = int(unseen_labels_raw.max())
    print(f'Unseen raw label range: [{unseen_source_min}, {unseen_source_max}]')

    dataset = ConcatDataset([seen_dataset, unseen_raw_dataset])

    all_data = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                             shuffle=True, num_workers=workers)




    """
    ====================================
    2、Load model
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Create the generator
    net = build_data_parallel_net(num_classes=args.seen_num_classes, ngpu=ngpu, device=device)
    print('device', device)
    print(net)

    state_dict = torch.load('./result/'+'/Compress_Q='+ str(Compress_Q)+'.pth', weights_only=True)
    net.load_state_dict(state_dict)

    """
    ====================================
    2、Feature extraction
    """


    x = torch.randn(10, 30, 96, 96).to(device)
    features = net(x=x, return_feature=True)
    print(features.shape)






    """
    ====================================
    3、unseen fine-tuning
    """
    print('Starting unseen fine-tuning...')
    # t follows the original seen-data split setting: 70% train / 30% test.
    t = seen_dataset
    seen_train_size = int(0.7 * len(t))
    seen_test_size = len(t) - seen_train_size
    seen_train_pool, seen_test_dataset = torch.utils.data.random_split(t, [seen_train_size, seen_test_size])

    # From seen 70%, sample 30% to join unseen fine-tune train set.
    seen_finetune_size = max(1, int(0.3 * len(seen_train_pool)))
    seen_pool_remain_size = len(seen_train_pool) - seen_finetune_size
    seen_finetune_dataset, _ = torch.utils.data.random_split(
        seen_train_pool,
        [seen_finetune_size, seen_pool_remain_size]
    )

    # Use only multicontact dataset: 10% for fine-tune, 90% for test.
    unseen_train_size = max(1, int(0.10 * len(unseen_raw_dataset)))
    unseen_test_size = len(unseen_raw_dataset) - unseen_train_size
    unseen_train_dataset, unseen_test_dataset = torch.utils.data.random_split(
        unseen_raw_dataset,
        [unseen_train_size, unseen_test_size]
    )

    # Parse multicontact labels as 1-based ids, e.g. "4,8" -> indices [3,7].
    multicontact_label_ids = [int(x.strip()) for x in args.multicontact_label_ids.split(',') if x.strip()]
    multicontact_label_indices = [x - 1 for x in multicontact_label_ids]
    for idx in multicontact_label_indices:
        if idx < 0 or idx >= args.seen_num_classes:
            raise ValueError(f'multicontact label index out of range: {idx + 1}')

    seen_finetune_multilabel = SingleLabelToMultiHotDataset(seen_finetune_dataset, args.seen_num_classes)
    seen_test_multilabel = SingleLabelToMultiHotDataset(seen_test_dataset, args.seen_num_classes)
    unseen_train_multilabel = FixedMultiHotDataset(unseen_train_dataset, args.seen_num_classes, multicontact_label_indices)
    unseen_test_multilabel = FixedMultiHotDataset(unseen_test_dataset, args.seen_num_classes, multicontact_label_indices)

    finetune_train_dataset = ConcatDataset([seen_finetune_multilabel, unseen_train_multilabel])
    final_test_dataset = ConcatDataset([seen_test_multilabel, unseen_test_multilabel])

    finetune_loader = torch.utils.data.DataLoader(
        finetune_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
    )
    final_test_loader = torch.utils.data.DataLoader(
        final_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )

    total_num_classes = args.seen_num_classes
    print(f'Multi-label fine-tuning classes: total={total_num_classes}, multicontact_labels={multicontact_label_ids}')
    print(
        f'Fine-tune train composition: '
        f'seen_from_70%={len(seen_finetune_dataset)}, unseen_10%={len(unseen_train_dataset)}, '
        f'total={len(finetune_train_dataset)}'
    )

    # Freeze feature extractor and train only the output layer.
    for name, param in net.module.named_parameters():
        param.requires_grad = False
    for param in net.module.fc.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(net.module.fc.parameters(), lr=args.finetune_lr)
    loss_function = nn.BCEWithLogitsLoss()

    net.train()
    for epoch in range(args.finetune_epochs):
        epoch_loss = 0.0
        sample_count = 0
        for ft_data in finetune_loader:
            ft_sensor, ft_labels = ft_data
            ft_sensor = ft_sensor.to(device, dtype=torch.float)
            ft_labels = ft_labels.to(device, dtype=torch.float)

            optimizer.zero_grad()
            outputs = net(x=ft_sensor, return_feature=False)
            loss = loss_function(outputs, ft_labels)
            loss.backward()
            optimizer.step()

            batch_size_now = ft_labels.size(0)
            epoch_loss += loss.item() * batch_size_now
            sample_count += batch_size_now

        mean_loss = epoch_loss / max(1, sample_count)
        print(f'finetune epoch [{epoch + 1}/{args.finetune_epochs}] loss: {mean_loss:.4f}')

    # Final test: seen 30% + multicontact 88%.
    net.eval()
    label_all = []
    probs_all = []
    with torch.no_grad():
        for test_data in final_test_loader:
            test_sensor, test_labels = test_data
            test_sensor = test_sensor.to(device, dtype=torch.float)
            test_labels = test_labels.to(device, dtype=torch.float)

            outputs = net(x=test_sensor, return_feature=False)
            probs = torch.sigmoid(outputs)
            label_all.append(test_labels.cpu().numpy())
            probs_all.append(probs.cpu().numpy())

    label_all = np.concatenate(label_all, axis=0)
    probs_all = np.concatenate(probs_all, axis=0)

    # Evaluate threshold curves on the multicontact target labels only.
    y_true = label_all[:, multicontact_label_indices].astype(np.int64)
    y_prob = probs_all[:, multicontact_label_indices]

    thresholds = np.linspace(0.05, 0.95, 19)
    precision_curve = []
    recall_curve = []
    f1_curve = []

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(np.int64)
        precision, recall, f1 = compute_micro_prf(y_true, y_pred)

        precision_curve.append(precision)
        recall_curve.append(recall)
        f1_curve.append(f1)

    best_idx = int(np.argmax(f1_curve))
    best_thr = float(thresholds[best_idx])
    best_f1 = float(f1_curve[best_idx])
    best_precision = float(precision_curve[best_idx])
    best_recall = float(recall_curve[best_idx])
    print(
        f'Best threshold={best_thr:.2f}, '
        f'Precision={best_precision:.3f}, Recall={best_recall:.3f}, F1={best_f1:.3f}'
    )

    plt.figure(figsize=(9, 6))
    plt.plot(thresholds, f1_curve, marker='o', linewidth=2, label='F1')
    plt.plot(thresholds, precision_curve, marker='s', linewidth=2, label='Precision')
    plt.plot(thresholds, recall_curve, marker='^', linewidth=2, label='Recall')
    plt.axvline(best_thr, color='gray', linestyle='--', linewidth=1.5, label=f'Best thr={best_thr:.2f}')

    plt.title(f'Threshold Sweep (Q={Compress_Q})', fontsize=15, fontweight='bold')
    plt.xlabel('Threshold', fontsize=13, fontweight='bold')
    plt.ylabel('Score', fontsize=13, fontweight='bold')
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    cm_name = f"./result/threshold_metrics_multicontact_Q{Compress_Q}.png"
    plt.savefig(cm_name, format='png', dpi=600, bbox_inches='tight')
    plt.close()
    print('Saved threshold metrics figure:', cm_name)




print('Finished Test')