# -*- coding: utf-8 -*-
"""
Test TSNE network
==============
**Author**: `zhibin Li`__
# python test_TSNE.py

"""
# ========================= Standard Run Notes =========================
# Script role: Evaluate gesture-recognition model and export TSNE,
#              test accuracy, and confusion matrix.
# Quick run: python test_TSNE.py
# Optional args:
#   --seed <int>            Random seed for reproducibility.
#   --train_log_dir <path>  Directory for checkpoint and output figures.
#   --compress_q <int>      Compression factor, 0 means no compression.
#   --data_path <path>      Gesture dataset root path.
#   --test_ratio <float>    Test split ratio for accuracy/CM evaluation.
# =====================================================================
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import random
import argparse
import os

from dataset import dataload
import model.Models as Models

from sklearn.metrics import davies_bouldin_score, confusion_matrix
import seaborn as sns


from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')  # non-interactive backend

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=123123)
parser.add_argument('--train_log_dir', type=str, default='./result')
parser.add_argument('--compress_q', type=int, default=2001)
parser.add_argument('--data_path', type=str, default=r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Gesture_data')
parser.add_argument('--test_ratio', type=float, default=0.3)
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


if __name__ == "__main__":
    setup_seed(args.seed)

    """
    ====================================
    0. Training parameters
    """
    # Number of workers for dataloader
    workers = 10

    # Batch size during training
    batch_size = 20

    # Number of GPUs available. Use 0 for CPU mode.
    ngpu = 4

    # Compress factor
    Compress_Q = args.compress_q

    """
    ====================================
    1. Load data
    """
    data_path = args.data_path
    full_dataset = dataload.Gesture_Dataset(data_path, Compress_Q=Compress_Q)

    # TSNE uses the full dataset (to observe overall feature distribution).
    full_loader = torch.utils.data.DataLoader(
        full_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )

    # Accuracy and confusion matrix use only the test subset,
    # avoiding over-optimistic results from evaluating on the full dataset.
    train_size = int((1.0 - args.test_ratio) * len(full_dataset))
    test_size = len(full_dataset) - train_size
    _, test_dataset = torch.utils.data.random_split(full_dataset, [train_size, test_size])
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )

    """
    ====================================
    2. Load model
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Create the network
    net = Models.CNN_3D_Lite(num_classes=10).to(device)
    net = nn.DataParallel(net, list(range(ngpu)))
    print('device', device)
    print(net)

    ckpt_path = os.path.join(args.train_log_dir, f'Compress_Q={Compress_Q}.pth')
    state_dict = torch.load(ckpt_path, weights_only=True)
    net.load_state_dict(state_dict)

    """
    ====================================
    3. Feature extraction for TSNE (full dataset)
    """
    net.eval()

    feature_all = []
    label_all_tsne = []

    with torch.no_grad():
        for full_data in full_loader:
            full_sensor, full_labels = full_data
            full_labels = full_labels.view(full_labels.size(0))
            full_sensor = full_sensor.to(device, dtype=torch.float)
            full_labels = full_labels.to(device, dtype=torch.long)

            feature_all.append(net(full_sensor, return_feature=True).cpu().numpy())
            label_all_tsne.append(full_labels.cpu().numpy())

    feature_all = np.concatenate(feature_all, axis=0)
    label_all_tsne = np.concatenate(label_all_tsne, axis=0)

    print('feature_shape(full):', feature_all.shape)
    print('label_shape(full):', label_all_tsne.shape)

    """
    ====================================
    4. T-SNE (full dataset)
    """

    X_2d = TSNE(
        n_components=2,
        perplexity=30,  # stronger local stretching
        learning_rate=500,  # smoother convergence
        init='pca',  # better initial distribution
        random_state=1212
    ).fit_transform(feature_all)

    dbi = davies_bouldin_score(X_2d, label_all_tsne)
    print("Davies-Bouldin Index (DBI):", dbi)

    plt.figure(figsize=(8, 6))
    cmap = plt.get_cmap('tab10')
    labels_unique = np.unique(label_all_tsne)

    # Draw each class separately for legend labeling
    for label in labels_unique:
        idx = label_all_tsne == label
        plt.scatter(
            X_2d[idx, 0], X_2d[idx, 1],
            c=[cmap(label)],
            label=f'Class {label}',
            s=15
        )

    plt.title("TSNE visualized in 2D")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")

    # Add right-side legend for easy class identification.
    plt.legend(title="Class", loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0.)
    plt.tight_layout()

    out_name = os.path.join(args.train_log_dir, f"ts_Q{Compress_Q}_D{dbi:.2f}")
    plt.savefig(f"{out_name}.svg", format='svg', bbox_inches='tight')
    plt.savefig(f"{out_name}.png", format='png', bbox_inches='tight')
    plt.close()

    """
    ====================================
    5. Accuracy + Confusion Matrix (test split only)
    """

    acc = 0.0
    label_all_test = []
    pred_all_test = []

    with torch.no_grad():
        for test_data in test_loader:
            test_sensor, test_labels = test_data
            test_labels = test_labels.view(test_labels.size(0))
            test_sensor = test_sensor.to(device, dtype=torch.float)
            test_labels = test_labels.to(device, dtype=torch.long)

            outputs = net(test_sensor, return_feature=False)
            predict_y = torch.max(outputs, dim=1)[1]

            acc += (predict_y == test_labels).sum().item()
            label_all_test.append(test_labels.cpu().numpy())
            pred_all_test.append(predict_y.cpu().numpy())

    test_num = len(test_dataset)
    test_accurate = acc / test_num
    print(f'test_accuracy (Compress_Q={Compress_Q}): {test_accurate:.3f}')

    label_all_test = np.concatenate(label_all_test, axis=0)
    pred_all_test = np.concatenate(pred_all_test, axis=0)

    """
    ====================================
    6. Confusion Matrix (test split)
    """

    class_ids = np.arange(net.module.fc.out_features)
    cm = confusion_matrix(label_all_test, pred_all_test, labels=class_ids)

    # Normalize by true-label rows and convert to percentage.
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

    plt.title(f"Confusion Matrix (%) (Q={Compress_Q}, Acc={test_accurate:.3f})", fontsize=24, fontweight='bold', pad=14)
    plt.xlabel("Predicted Label", fontsize=22, fontweight='bold')
    plt.ylabel("True Label", fontsize=22, fontweight='bold')
    plt.xticks(fontsize=18, fontweight='bold')
    plt.yticks(fontsize=18, fontweight='bold')
    plt.tight_layout()

    cm_name = os.path.join(args.train_log_dir, f"cm_Q{Compress_Q}_A{test_accurate:.3f}.png")
    plt.savefig(cm_name, format='png', dpi=600, bbox_inches='tight')
    plt.close()

    print('Saved TSNE:', f'{out_name}.png / {out_name}.svg')
    print('Saved confusion matrix:', cm_name)

print('Finished Test')
