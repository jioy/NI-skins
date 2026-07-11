# -*- coding: utf-8 -*-
"""
Test TSNE network
==============
**Author**: `zhibin Li`__
# python test_TSNE.py

"""
# ========================= Standard Run Notes =========================
# Script role: Evaluate model features and export TSNE visualization.
# Quick run: python test_TSNE.py
# Optional args:
#   --seed <int>            Random seed for reproducibility.
#   --train_log_dir <path>  Directory for logs.
#   --compress_q <int>      Compression factor, 0 means no compression.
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
from tqdm import tqdm
import os
from tensorboardX import SummaryWriter

from dataset import dataload
import model.Models as Models

from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import confusion_matrix
import seaborn as sns


from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=123123)
parser.add_argument('--train_log_dir', type=str, default='./result')
parser.add_argument('--compress_q', type=int, default=4001)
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


# ------------------------- Main Entry -------------------------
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

    # Learning rate for optimizers
    lr = 0.001

    # Beta1 hyperparam for Adam optimizers
    beta1 = 0.5

    # Compress factor
    Compress_Q = args.compress_q

    """
    ====================================
    1. Load data
    """
    data_path = r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data'
    dataset = dataload.Object_Dataset(data_path, Compress_Q=Compress_Q)

    all_data = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                             shuffle=True, num_workers=workers)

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

    state_dict = torch.load('./result/' + '/Compress_Q=' + str(Compress_Q) + '.pth', weights_only=True)
    net.load_state_dict(state_dict)

    """
    ====================================
    3. Feature extraction
    """
    x = torch.randn(10, 30, 96, 96).to(device)
    features = net(x, return_feature=True)
    print(features.shape)

    """
    ====================================
    4. Test
    """
    net.eval()

    feature_all = []
    label_all = []

    with torch.no_grad():
        for val_data in all_data:
            val_sensor, val_labels = val_data
            val_labels = val_labels.view(val_labels.size(0))
            val_sensor = val_sensor.to(device, dtype=torch.float)  # convert to uniform data format
            val_labels = val_labels.to(device, dtype=torch.long)

            feature_all.append(net(val_sensor, return_feature=True).cpu().numpy())
            label_all.append(val_labels.cpu().numpy())

        feature_all = np.concatenate(feature_all, axis=0)
        label_all = np.concatenate(label_all, axis=0)

    """
    ====================================
    5. T-SNE
    """

    print('feature_shape:', feature_all.shape)
    print('label_shape:', label_all.shape)

    X_2d = TSNE(
        n_components=2,
        perplexity=30,  # stronger local stretching
        learning_rate=500,  # smoother convergence
        init='pca',  # better initial distribution
        random_state=1212
    ).fit_transform(feature_all)

    dbi = davies_bouldin_score(X_2d, label_all)
    print("Davies-Bouldin Index (DBI):", dbi)

    plt.figure(figsize=(9, 7))
    cmap = plt.get_cmap('tab20')
    labels_unique = np.unique(label_all)

    print('Class ids in TSNE:', labels_unique)

    for label in labels_unique:
        idx = label_all == label
        plt.scatter(
            X_2d[idx, 0], X_2d[idx, 1],
            c=[cmap(label)],
            label=f'Class {label}',
            s=15
        )

    plt.title("TSNE visualized in 2D")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title="Class", loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0.)
    plt.tight_layout()

    out_name = f"./result/ts_Q{Compress_Q}_D{dbi:.2f}"
    plt.savefig(f"{out_name}.svg", format='svg', bbox_inches='tight')
    plt.savefig(f"{out_name}.png", format='png', bbox_inches='tight')
    plt.close()

    print('Finished Test')
