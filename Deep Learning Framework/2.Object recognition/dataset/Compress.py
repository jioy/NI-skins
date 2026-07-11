'''
IWT_coding
==============
**Author**: `zhibin Li`__
'''
# ========================= Standard Run Notes =========================
# Script role: Compression utility module (IWT + entropy coding helpers).
# Quick run: python dataset/Compress.py
# Note: __main__ currently initializes class only and is for smoke testing.
# =====================================================================
# python ./Method/Model.py

import pywt
import zlib
import time
import pandas as pd
import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # non-GUI backend

from scipy.ndimage import gaussian_filter
from skimage.transform import resize
import torch

from skimage.metrics import structural_similarity as compare_ssim


class IWT_coding():
    def __init__(self, Sparsity_Q=1):  # quantization factor
        super(IWT_coding, self).__init__()
        self.Sparsity_Q = Sparsity_Q

    def integer_wavelet_compress(self, data, wavelet='bior1.3'):
        assert np.issubdtype(data.dtype, np.integer), "Input must be integer type"

        # Use lifting wavelet for multi-dimensional wavelet decomposition
        coeffs = pywt.wavedecn(data, wavelet=wavelet, mode='periodization', axes=(0, 1, 2), level=2)

        # Convert to uniform array form
        arr, coeff_slices = pywt.coeffs_to_array(coeffs)

        # Round and convert to integer (true "integer wavelet coefficients")
        arr_int = np.round(arr/self.Sparsity_Q).astype(np.int32)

        return arr_int, coeff_slices, arr.shape

    def integer_wavelet_decompress(self, arr_q, coeff_slices, original_shape, wavelet='bior1.3'):
        # Prepare array for inverse wavelet transform
        arr_rec = arr_q * self.Sparsity_Q

        # Reconstruct wavelet coefficient structure
        coeffs = pywt.array_to_coeffs(arr_rec.reshape(original_shape), coeff_slices, output_format='wavedecn')

        # Inverse wavelet transform
        data_rec = pywt.waverecn(coeffs, wavelet=wavelet, mode='periodization', axes=(0, 1, 2))

        # Restore to integer
        return np.round(data_rec).astype(np.int16)

    def entropy_encode(self, data):
        flat_bytes = data.tobytes()
        return zlib.compress(flat_bytes)

    def entropy_decode(self, encoded, shape, dtype):
        flat_bytes = zlib.decompress(encoded)
        return np.frombuffer(flat_bytes, dtype=dtype).reshape(shape)

    def compress_decompress(self, original_data, Sparsity_Q=1):

        self.Sparsity_Q = Sparsity_Q  # quantization factor
        original_data = original_data.astype(np.int16)

        # Compression pipeline
        start_time = time.time()
        arr_q, coeff_slices, shape = self.integer_wavelet_compress(original_data)
        compressed = self.entropy_encode(arr_q)
        compress_time = time.time() - start_time

        # Decompression
        start_time = time.time()
        arr_q_decoded = self.entropy_decode(compressed, shape, arr_q.dtype)
        reconstructed_data = self.integer_wavelet_decompress(arr_q_decoded, coeff_slices, shape)
        decompress_time = time.time() - start_time

        # Evaluation
        original_size = original_data.nbytes
        compressed_size = len(compressed)
        compression_ratio = original_size / compressed_size
        max_error = np.max(np.abs(original_data - reconstructed_data))
        is_lossless = np.array_equal(original_data, reconstructed_data)
        rmse = np.sqrt(np.mean((original_data - reconstructed_data) ** 2))
        ssim_value = ssim(original_data, reconstructed_data, data_range=original_data.max())

        return compression_ratio, ssim_value

    def compress_out(self, original_data, Sparsity_Q=1):

        self.Sparsity_Q = Sparsity_Q  # quantization factor
        original_data = original_data.astype(np.int16)

        # Compression pipeline
        start_time = time.time()
        arr_q, coeff_slices, shape = self.integer_wavelet_compress(original_data)
        compressed = self.entropy_encode(arr_q)
        compress_time = time.time() - start_time

        # Decompression
        start_time = time.time()
        arr_q_decoded = self.entropy_decode(compressed, shape, arr_q.dtype)
        reconstructed_data = self.integer_wavelet_decompress(arr_q_decoded, coeff_slices, shape)
        decompress_time = time.time() - start_time

        return reconstructed_data

    def save_png(self, save_data, output_path="./result/original_data.png", upscale_size=(640, 640), sigma=3):
        """
        Upscale a 96x96 image to 640x640, apply Gaussian smoothing, and save as a heatmap PNG.

        Parameters:
        - save_data: 2D numpy array (original image)
        - output_path: file save path
        - upscale_size: target image size (default 640x640)
        - sigma: Gaussian smoothing parameter, larger = smoother
        """
        # Step 1: Upscale to 640x640
        # Set clipping min and max values
        min_val = np.percentile(save_data, 5)  # 5th percentile as lower bound
        max_val = np.percentile(save_data, 95)  # 95th percentile as upper bound

        # Clip data to reasonable range
        save_data = np.clip(save_data, min_val, max_val)
        upscaled = resize(save_data, upscale_size, order=3, mode='reflect', anti_aliasing=True)

        # Step 2: Gaussian smoothing
        smoothed = gaussian_filter(upscaled, sigma=sigma)

        # Step 3: Plot
        fig, ax = plt.subplots(figsize=(12, 12))  # output size
        ax.imshow(smoothed, cmap='cividis', interpolation='nearest')
        plt.axis('off')
        plt.savefig(output_path, dpi=600, bbox_inches='tight', pad_inches=0)
        plt.close()


# ------------------------- Main Entry -------------------------
if __name__ == '__main__':
    # Set quantization factor
    target_sparsity = 0
    Comp_Method = IWT_coding(target_sparsity=target_sparsity)
