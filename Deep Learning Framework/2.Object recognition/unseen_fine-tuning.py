# -*- coding: utf-8 -*-
"""
Unseen Object Fine-tuning
=========================
**Author**: `zhibin Li`__
# python unseen_fine-tuning.py

"""
# ========================= Standard Run Notes =========================
# Script role: Fine-tune object recognition model for unseen objects
#              with expanded classifier head and evaluate accuracy/CM.
# Quick run: python unseen_fine-tuning.py
# Optional args:
#   --seed <int>                Random seed for reproducibility.
#   --train_log_dir <path>      Directory for checkpoints and logs.
#   --compress_q <int>          Compression factor, 0 means no compression.
#   --seen_data_path <path>     Seen object dataset root path.
#   --unseen_data_path <path>   Unseen object dataset root path.
#   --seen_num_classes <int>    Number of seen classes (default 10).
#   --finetune_epochs <int>     Fine-tuning epochs (default 10).
#   --finetune_lr <float>       Fine-tuning learning rate (default 6e-4).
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
from sklearn.metrics import confusion_matrix
import seaborn as sns


from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=123123)
parser.add_argument('--train_log_dir', type=str, default='./result')
parser.add_argument('--compress_q', type=int, default=2001)
parser.add_argument('--seen_data_path', type=str, default=r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data')
parser.add_argument('--unseen_data_path', type=str, default=r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Unseen_data')
parser.add_argument('--seen_num_classes', type=int, default=10)
parser.add_argument('--finetune_epochs', type=int, default=10)
parser.add_argument('--finetune_lr', type=float, default=6e-4)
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

    unseen_dataset = LabelRemapDataset(
        unseen_raw_dataset,
        source_min_label=unseen_source_min,
        target_start_label=args.seen_num_classes,
    )
    dataset = ConcatDataset([seen_dataset, unseen_dataset])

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
    Test
    """
    net.eval()
    epoch_loss = 0.0
    feture_all = []
    lable_all = []

    with torch.no_grad():
        for val_data in all_data:
            val_sensor, val_labels = val_data
            val_labels = val_labels.view(val_labels.size(0))
            val_sensor = val_sensor.to(device, dtype=torch.float)  # convert to uniform data format
            val_labels = val_labels.to(device, dtype=torch.long)


            feture_all.append(net(x=val_sensor, return_feature=True).cpu().numpy())
            lable_all.append(val_labels.cpu().numpy())

        feture_all = np.concatenate(feture_all, axis=0)
        lable_all = np.concatenate(lable_all, axis=0)






        

    """
    ====================================
    T-SNE
    """

    print('feture_shape:', feture_all.shape)
    print('lable_shape:', lable_all.shape)

    X_2d = TSNE(
        n_components=2,
        perplexity=30,  # stronger local stretching
        learning_rate=500,  # smoother convergence
        init='pca',  # better initial distribution
        random_state=1212
    ).fit_transform(feture_all)

    dbi = davies_bouldin_score(X_2d, lable_all)
    print("Davies-Bouldin Index (DBI):", dbi)

    plt.figure(figsize=(9, 7))
    cmap = plt.get_cmap('tab20')
    labels_unique = np.unique(lable_all)

    print('Class ids in TSNE:', labels_unique)

    for label in labels_unique:
        idx = lable_all == label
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

    out_name = f"./result/ts_13class_Q{Compress_Q}_D{dbi:.2f}"
    plt.savefig(f"{out_name}.svg", format='svg', bbox_inches='tight')
    plt.savefig(f"{out_name}.png", format='png', bbox_inches='tight')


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

    # From seen 70%, sample 15% to join unseen fine-tune train set.
    seen_finetune_size = max(1, int(0.15 * len(seen_train_pool)))
    seen_pool_remain_size = len(seen_train_pool) - seen_finetune_size
    seen_finetune_dataset, _ = torch.utils.data.random_split(
        seen_train_pool,
        [seen_finetune_size, seen_pool_remain_size]
    )

    # Use only unseen_dataset: 12% for fine-tune, 88% for test.
    unseen_train_size = max(1, int(0.12 * len(unseen_dataset)))
    unseen_test_size = len(unseen_dataset) - unseen_train_size
    unseen_train_dataset, unseen_test_dataset = torch.utils.data.random_split(
        unseen_dataset,
        [unseen_train_size, unseen_test_size]
    )

    finetune_train_dataset = ConcatDataset([seen_finetune_dataset, unseen_train_dataset])
    final_test_dataset = ConcatDataset([seen_test_dataset, unseen_test_dataset])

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

    unseen_num_classes = len(np.unique(unseen_labels_raw))
    total_num_classes = args.seen_num_classes + unseen_num_classes
    print(f'Fine-tuning classes: seen={args.seen_num_classes}, unseen={unseen_num_classes}, total={total_num_classes}')
    print(
        f'Fine-tune train composition: '
        f'seen_from_70%={len(seen_finetune_dataset)}, unseen_10%={len(unseen_train_dataset)}, '
        f'total={len(finetune_train_dataset)}'
    )

    # Rebuild classifier head to 12 classes while keeping pretrained 10-class logits.
    old_fc = net.module.fc
    new_fc = nn.Linear(old_fc.in_features, total_num_classes).to(device)
    with torch.no_grad():
        new_fc.weight[:args.seen_num_classes].copy_(old_fc.weight)
        new_fc.bias[:args.seen_num_classes].copy_(old_fc.bias)
    net.module.fc = new_fc

    # Freeze feature extractor and train only the output layer.
    for name, param in net.module.named_parameters():
        param.requires_grad = False
    for param in net.module.fc.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(net.module.fc.parameters(), lr=args.finetune_lr)
    loss_function = nn.CrossEntropyLoss()

    net.train()
    for epoch in range(args.finetune_epochs):
        epoch_loss = 0.0
        sample_count = 0
        for ft_data in finetune_loader:
            ft_sensor, ft_labels = ft_data
            ft_labels = ft_labels.view(ft_labels.size(0))
            ft_sensor = ft_sensor.to(device, dtype=torch.float)
            ft_labels = ft_labels.to(device, dtype=torch.long)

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

    # Final test: seen 30% + unseen 90%.
    net.eval()
    acc = 0.0
    label_all = []
    pred_all = []
    with torch.no_grad():
        for test_data in final_test_loader:
            test_sensor, test_labels = test_data
            test_labels = test_labels.view(test_labels.size(0))
            test_sensor = test_sensor.to(device, dtype=torch.float)
            test_labels = test_labels.to(device, dtype=torch.long)

            outputs = net(x=test_sensor, return_feature=False)
            predict_y = torch.max(outputs, dim=1)[1]

            acc += (predict_y == test_labels).sum().item()
            label_all.append(test_labels.cpu().numpy())
            pred_all.append(predict_y.cpu().numpy())

    label_all = np.concatenate(label_all, axis=0)
    pred_all = np.concatenate(pred_all, axis=0)
    test_num = len(final_test_dataset)
    test_accuracy = acc / test_num
    print(f'Fine-tune test_accuracy (12-class): {test_accuracy:.3f}')

    class_ids = np.arange(total_num_classes)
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
        annot_kws={'size': 12, 'weight': 'bold'}
    )
    cbar = plt.gca().collections[0].colorbar
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label('Percentage (%)', fontsize=16, fontweight='bold')

    plt.title(
        f'Fine-tuned Confusion Matrix (%) (Q={Compress_Q}, Acc={test_accuracy:.3f})',
        fontsize=18,
        fontweight='bold',
        pad=12
    )
    plt.xlabel('Predicted Label', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=16, fontweight='bold')
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=12, fontweight='bold')
    plt.tight_layout()

    cm_name = f"./result/cm_finetune_12class_Q{Compress_Q}_A{test_accuracy:.3f}.png"
    plt.savefig(cm_name, format='png', dpi=600, bbox_inches='tight')
    plt.close()
    print('Saved fine-tuned confusion matrix:', cm_name)




print('Finished Test')