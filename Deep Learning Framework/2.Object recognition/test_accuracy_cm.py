# -*- coding: utf-8 -*-
"""
Test network with random split and confusion matrix
==============
**Author**: `zhibin Li`
# python test_accuracy_cm.py

"""
import argparse
import os
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from dataset import dataload
import model.Models as Models


parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=123123)
parser.add_argument('--train_log_dir', type=str, default='./result')
parser.add_argument('--compress_q', type=int, default=4001)
parser.add_argument('--data_path', type=str, default=r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data')
args = parser.parse_args()


def setup_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    setup_seed(args.seed)

    workers = 10
    batch_size = 20
    ngpu = 4
    compress_q = args.compress_q

    # 1) Load full data pool.
    # Note: The TSNE visualization script (test_TSNE.py) uses the full dataset to observe
    # overall feature distribution. This script only performs classification evaluation,
    # so we will split an independent test subset from full_dataset below.
    full_dataset = dataload.Object_Dataset(root_dir=args.data_path, Compress_Q=compress_q)

    # 2) Use the same random split strategy as train.py.
    # Evaluation (accuracy/confusion matrix) only uses test_dataset, avoiding
    # over-optimistic results from evaluating on the full dataset.
    train_size = int(0.7 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    _, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
    )

    # 3) Build model and load trained checkpoint.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Models.CNN_3D_Lite(num_classes=10).to(device)
    net = nn.DataParallel(net, list(range(ngpu)))
    print('device', device)

    ckpt_path = os.path.join(args.train_log_dir, f'Compress_Q={compress_q}.pth')
    state_dict = torch.load(ckpt_path, weights_only=True)
    net.load_state_dict(state_dict)

    # 4) Compute accuracy and predictions only on test_loader (split test set).
    net.eval()
    acc = 0.0
    label_all = []
    pred_all = []

    with torch.no_grad():
        for test_data in test_loader:
            test_sensor, test_labels = test_data
            test_labels = test_labels.view(test_labels.size(0))
            test_sensor = test_sensor.to(device, dtype=torch.float)
            test_labels = test_labels.to(device, dtype=torch.long)

            outputs = net(test_sensor)
            predict_y = torch.max(outputs, dim=1)[1]

            acc += (predict_y == test_labels).sum().item()
            label_all.append(test_labels.cpu().numpy())
            pred_all.append(predict_y.cpu().numpy())

    val_num = test_dataset.__len__()
    val_accurate = acc / val_num
    print(f'test_accuracy (Compress_Q={compress_q}): {val_accurate:.3f}')

    label_all = np.concatenate(label_all, axis=0)
    pred_all = np.concatenate(pred_all, axis=0)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        label_all, pred_all, average='macro', zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        label_all, pred_all, average='weighted', zero_division=0
    )

    print(
        f'Precision/Recall/F1 (macro): '
        f'{p_macro:.3f} / {r_macro:.3f} / {f1_macro:.3f}'
    )
    print(
        f'Precision/Recall/F1 (weighted): '
        f'{p_weighted:.3f} / {r_weighted:.3f} / {f1_weighted:.3f}'
    )

    # 5) Draw confusion matrix based on test_dataset predictions.
    class_ids = np.arange(net.module.fc.out_features)
    cm = confusion_matrix(label_all, pred_all, labels=class_ids)

    with np.errstate(divide='ignore', invalid='ignore'):
        cm_percent = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)
        cm_percent = np.nan_to_num(cm_percent) * 100.0

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_percent,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        cbar=True,
        square=True,
        xticklabels=class_ids,
        yticklabels=class_ids,
        linewidths=0.5,
        linecolor='white',
        annot_kws={'size': 20, 'weight': 'bold'}
    )
    cbar = plt.gca().collections[0].colorbar
    cbar.ax.tick_params(labelsize=16)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight('bold')
    cbar.set_label('Percentage (%)', fontsize=20, fontweight='bold')

    plt.title(f'Confusion Matrix (%) (Q={compress_q}, Acc={val_accurate:.3f})', fontsize=24, fontweight='bold', pad=14)
    plt.xlabel('Predicted Label', fontsize=22, fontweight='bold')
    plt.ylabel('True Label', fontsize=22, fontweight='bold')
    plt.xticks(fontsize=18, fontweight='bold')
    plt.yticks(fontsize=18, fontweight='bold')
    plt.tight_layout()

    cm_name = os.path.join(args.train_log_dir, f'cm_Q{compress_q}_A{val_accurate:.3f}.png')
    plt.savefig(cm_name, format='png', dpi=600, bbox_inches='tight')
    plt.close()

    print('Saved confusion matrix:', cm_name)
    print('Finished Test')


#####
