# -*- coding: utf-8 -*-
"""
main
==============
**Author**: `zhibin Li`__

python Compression_evaluation.py
"""

import dataset.dataload as dataload  # load dataset
import Method.Model as Models  # load compression model
import numpy as np
import time
import pandas as pd
from skimage.metrics import structural_similarity as ssim


if __name__ == "__main__":

    """
    ====================================
    1. Load data
    """
    X = []  # all samples
    y = []  # corresponding labels

    obj_path = r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data'
    trainset = dataload.Grasp_Dataset(obj_path)
    print(trainset.__len__())
    for i in range(trainset.__len__()):
        sensordata, label = trainset.__getitem__(i)
        X.append(sensordata)
        y.append(label)

    ges_path = r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Gesture_data'
    trainset = dataload.Grasp_Dataset(ges_path)
    print(trainset.__len__())
    for i in range(trainset.__len__()):
        sensordata, label = trainset.__getitem__(i)
        X.append(sensordata)
        y.append(label)

    data_sensor = np.array(X)
    data_lable = np.array(y)

    print(data_sensor.shape)

    """
       ====================================
       2. Compress test
    """

    original_data = data_sensor
    original_data = original_data.astype(np.int16)
    Comp_Method = Models.IWT_coding(Sparsity_Q = 1)

    results = []

    for Sparsity_Q in np.arange(1, 10500, 500):
        compression_ratio, ssim_value = Comp_Method.compress_decompress(original_data=original_data, Sparsity_Q = Sparsity_Q)
        print(f"Sparsity_Q={Sparsity_Q}, CR={compression_ratio:.4f}, SSIM={ssim_value:.4f}")
        results.append((Sparsity_Q, compression_ratio, ssim_value))

    for Sparsity_Q in np.arange(10500, 50500, 5000):
            compression_ratio, ssim_value = Comp_Method.compress_decompress(original_data=original_data, Sparsity_Q = Sparsity_Q)
            print(f"Sparsity_Q={Sparsity_Q}, CR={compression_ratio:.4f}, SSIM={ssim_value:.4f}")
            results.append((Sparsity_Q, compression_ratio, ssim_value))

    # Save as DataFrame
    df = pd.DataFrame(results, columns=["Sparsity_Q", "CompressionRatio", "SSIM"])

    # Write to Excel file
    df.to_excel("compression_resultsv2.xlsx", index=False)
