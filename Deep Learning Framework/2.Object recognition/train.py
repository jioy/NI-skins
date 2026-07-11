# -*- coding: utf-8 -*-
"""
Training network
==============
**Author**: `zhibin Li`__
# python train.py
nohup python train.py > trainlog.log 2>&1 &

"""
# ========================= Standard Run Notes =========================
# Script role: Train object-recognition model and save best checkpoint.
# Quick run: python train.py
# Optional args:
#   --seed <int>            Random seed for reproducibility.
#   --train_log_dir <path>  Directory for checkpoints and tensorboard logs.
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

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=123123, help='Random seed for reproducibility')
parser.add_argument('--train_log_dir', type=str, default='./result', help='Directory for checkpoints and tensorboard logs')
parser.add_argument('--compress_q', type=int, default=2000, help='Compression factor, 0 means no compression')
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

    # Number of training epochs
    num_epochs = 5

    # Learning rate for optimizers
    lr = 0.0005

    # Beta1 hyperparam for Adam optimizers
    beta1 = 0.5

    # Compress factor
    Compress_Q = args.compress_q

    """
    ====================================
    1. Load data
    """
    train_path = r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data'

    trainset = dataload.Object_Dataset(root_dir=train_path, Compress_Q=Compress_Q)

    # Train/validation split
    train_size = int(0.7 * len(trainset))
    vali_size = len(trainset) - train_size
    train_dataset, validation_dataset = torch.utils.data.random_split(trainset, [train_size, vali_size])

    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size,
                                             shuffle=True, num_workers=workers)

    validation_data = torch.utils.data.DataLoader(validation_dataset, batch_size=batch_size,
                                                  shuffle=False, num_workers=workers)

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

    """
    ====================================
    3. Initial setup
    """

    # Loss Functions and Optimizers
    loss_function = nn.CrossEntropyLoss()

    # Setup Adam optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=0.01)

    savetime = int(time.time())
    save_path = args.train_log_dir + '/Compress_Q=' + str(Compress_Q) + '.pth'

    cuda = True if torch.cuda.is_available() else False
    Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

    best_acc = 0.0
    Accuracy = []

    iteration = 0

    """
    ====================================
    4. Train
    """
    for epoch in range(num_epochs):
        ########################################## train ###############################################

        # Training progress bar
        train_loader_tqdm = tqdm(train_data, desc=f"Epoch [{epoch + 1}/{num_epochs}]")
        epoch_loss = 0.0
        acc = 0.0
        for step, data in enumerate(train_loader_tqdm):  # iterate training set, step starts from 0

            net.train()  # enable Dropout during training
            iteration = iteration + 1
            sensor, labels = data  # get images and labels
            labels = labels.view(labels.size(0))
            sensor = sensor.to(device, dtype=torch.float)  # move to device
            labels = labels.to(device, dtype=torch.long)

            optimizer.zero_grad()  # clear historical gradients
            outputs = net(sensor)  # forward pass

            loss = loss_function(outputs, labels)  # compute loss

            loss.backward()  # backward pass
            optimizer.step()  # update optimizer parameters

            # Update progress bar description
            train_loader_tqdm.set_postfix({
                'Train Loss': f'{loss.item():.4f}',
            })

            predict_y = torch.max(outputs, dim=1)[1]

            acc += (predict_y == labels.to(device)).sum().item()
            epoch_loss += loss.item()  # accumulate loss

        train_num = train_dataset.__len__()
        write.add_scalar('train_loss', epoch_loss/train_num, epoch)  # log training loss
        write.add_scalar('train_acc', acc/train_num, epoch)  # log training accuracy

        ########################################### validate ###########################################
        # Disable Dropout during validation
        net.eval()
        epoch_loss = 0.0
        acc = 0.0
        with torch.no_grad():
            for val_data in validation_data:
                val_sensor, val_labels = val_data
                val_labels = val_labels.view(val_labels.size(0))
                val_sensor = val_sensor.to(device, dtype=torch.float)  # convert to uniform data format
                val_labels = val_labels.to(device, dtype=torch.long)

                outputs = net(val_sensor)
                predict_y = torch.max(outputs, dim=1)[1]  # take index of max output as predicted label
                acc += (predict_y == val_labels.to(device)).sum().item()
                epoch_loss += loss_function(outputs, val_labels).item()  # accumulate loss

            val_num = validation_dataset.__len__()

            val_accurate = acc / val_num
            Accuracy.append(val_accurate)

            # Save checkpoint with highest validation accuracy
            if val_accurate > best_acc:
                best_acc = val_accurate
                torch.save(net.state_dict(), save_path)

            print('[epoch %d] test_accuracy: %.3f \n' %
                  (epoch + 1, val_accurate))

        write.add_scalar('val_loss', epoch_loss / val_num, epoch)  # log validation loss
        write.add_scalar('val_acc', val_accurate, epoch)  # log validation accuracy

    print('Finished Training')

    write.close()
