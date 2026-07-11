# -*- coding: utf-8 -*-
"""
main
==============
**Author**: `zhibin Li`__

python main_compress.py
"""

import dataset.dataload as dataload  # load dataset
import Method.Model as Models  # load compression model
import numpy as np
import time
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from sklearn.decomposition import PCA


if __name__ == "__main__":

    """
    ====================================
    1. Load data
    """
    obj_path = r'/root/data/usr/Zhibin/15.96x96_skins/Alldata/Gesture_data'
    trainset = dataload.Grasp_Dataset(obj_path)

    print(trainset.__len__())

    X = []  # all samples
    y = []  # corresponding labels

    for i in range(trainset.__len__()):
        sensordata, label = trainset.__getitem__(i)
        X.append(sensordata)
        y.append(label)

    data_sensor = np.array(X)
    data_lable = np.array(y)

    """
       ====================================
       2. Compress test
    """

    original_data = data_sensor
    original_data = original_data.astype(np.int16)

    # Set quantization factor
    Sparsity_Q = 10000
    Comp_Method = Models.IWT_coding(Sparsity_Q=Sparsity_Q)

    # Compression pipeline
    start_time = time.time()
    arr_q, coeff_slices, shape = Comp_Method.integer_wavelet_compress(original_data)
    compressed = Comp_Method.entropy_encode(arr_q)
    compress_time = time.time() - start_time

    # Decompression
    start_time = time.time()
    arr_q_decoded = Comp_Method.entropy_decode(compressed, shape, arr_q.dtype)
    reconstructed_data = Comp_Method.integer_wavelet_decompress(arr_q_decoded, coeff_slices, shape)
    decompress_time = time.time() - start_time

    # Evaluation
    original_size = original_data.nbytes
    compressed_size = len(compressed)
    compression_ratio = original_size / compressed_size
    max_error = np.max(np.abs(original_data - reconstructed_data))
    is_lossless = np.array_equal(original_data, reconstructed_data)
    rmse = np.sqrt(np.mean((original_data - reconstructed_data) ** 2))
    ssim_value = ssim(original_data, reconstructed_data, data_range=original_data.max())

    Comp_Method.save_png(original_data[80], output_path="./result/original_data.png")
    Comp_Method.save_png(reconstructed_data[80], output_path=f"./result/reconstructed_data_Q={Sparsity_Q}.png")

    df = pd.DataFrame({
        "Sparsity_Q": [Sparsity_Q],
        "Compress Time (s)": [compress_time],
        "Decompress Time (s)": [decompress_time],
        "Original Size (bytes)": [original_size],
        "Compressed Size (bytes)": [compressed_size],
        "Compression Ratio": [compression_ratio],
        "Lossless": [is_lossless],
        "Max Error": [max_error],
        "RMSE": [rmse],
        "SSIM": [ssim_value]
    })

    print(df.to_markdown())
