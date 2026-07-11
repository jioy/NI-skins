# Data and Code — Usage Guide

This project contains 1 tactile compression evaluation module and 3 tactile learning tasks:

0. **Tactile Compression Evaluation** (`1.TactileCompress_evaluation`) — Evaluate the relationship between IWT compression ratio and quantization factor Q
1. **Object Recognition** (`2.Object recognition`)
2. **Gesture Recognition** (`3.Gesture recognition`)
3. **Pain Estimation** (`4.Pain_model`)

The main data directory is `Alldata`. Compression evaluation scripts are located in `1.TactileCompress_evaluation`. Training and testing scripts are located in `2.Object recognition`, `3.Gesture recognition`, and `4.Pain_model`, respectively.

---

## 1. Project Directory Overview

- **1.TactileCompress_evaluation**
    - `main_compress.py`: Single-Q compression test (detailed metrics + reconstruction visualization)
    - `Compression_evaluation.py`: Multi-Q sweep evaluation, output compression ratio vs. SSIM table
    - `Method/Model.py`: IWT integer wavelet compression coding core (IWT + quantization + zlib entropy coding)
    - `dataset/dataload.py`: Tactile data loading

- **2.Object recognition**
    - `train.py`: Object recognition training
    - `test_accuracy_cm.py`: Test set accuracy and confusion matrix
    - `test_TSNE.py`: Feature visualization (t-SNE)
    - `dataset/dataload.py`: Object data loading and compression logic
    - `dataset/Compress.py`: IWT compression module for training
    - `model/Models.py`: Network architecture (CNN_3D_Lite)

- **3.Gesture recognition**
    - `train.py`: Gesture recognition training
    - `test_TSNE.py`: t-SNE (full dataset) + test set accuracy / confusion matrix
    - `dataset/dataload.py`: Gesture data loading and compression logic
    - `dataset/Compress.py`: IWT compression module for training
    - `model/Models.py`: Network architecture (CNN_3D_Lite)

- **4.Pain_model**
    - `train.py`: Pain level regression modeling and test output
    - `test_violinplot.py`: Read prediction results and generate violin/box plots
    - `dataset/dataload.py`: Extract 3-dimensional features from dual-sensor frames

- **Alldata**
    - `Obj_data`: Object recognition data (10 classes)
    - `Gesture_data`: Gesture recognition data (10 classes)
    - `Pain_data`: Pain regression data (0, 0.25, 0.5, 0.75, 1)
    - `Unseen_data` / `Multi-contact`: Extended experiment data

---

## 2. Data–Task Mapping

### 2.0 Tactile Compression Evaluation
- **Data path**: `Alldata/Obj_data` + `Alldata/Gesture_data` (joint evaluation)
- **Raw data**: 96×96 pressure frame arrays (int16), multi-frame 3D volumes
- **Compression method**: Integer Wavelet Transform (IWT, bior1.3, 2 levels) → quantization factor Q → zlib entropy coding
- **Evaluation metrics**: Compression Ratio (CR = original bytes / compressed bytes), SSIM, RMSE, max error, lossless determination
- **Reconstruction visualization**: Reconstructed frame heatmap comparison under different Q values

### 2.1 Object Recognition (10-class classification)
- **Data path**: `Alldata/Obj_data`
- **Class examples**: 1.Tennis, 2.Mouse, ..., 10.Camera
- **Data files**: `Pressure_sensor.h5` under each experiment directory (field: `Data frame`)
- **Data organization**: Each class typically has T1–T4 repeated experiments

### 2.2 Gesture Recognition (10-class classification)
- **Data path**: `Alldata/Gesture_data`
- **Class examples**: 1.Put, 2.Hit, ..., 10.Circle
- **Data files**: `Pressure_sensor.h5` under each experiment directory (field: `Data frame`)
- **Data organization**: Each class typically has T1–T4 repeated experiments

### 2.3 Pain Estimation (Regression)
- **Data path**: `Alldata/Pain_data`
- **Labels**: 0, 0.25, 0.5, 0.75, 1
- **Data files**: `Pressure_sensor.h5` under each experiment directory (fields: `Sensor1`, `Sensor2`)
- **Features**: max_pressure, activated_num, max_gradient (3 dimensions total)

---

## 3. Environment Setup

Python 3.9+ is recommended. Install the following packages:

- torch
- torchvision
- numpy
- matplotlib
- seaborn
- scikit-learn
- h5py
- pandas
- statsmodels
- tensorboardX
- tqdm
- PyWavelets (`pywt`, for IWT compression)
- thop (for model statistics, optional)

**Note**: The current scripts contain default data paths as Linux absolute paths (`/root/data/...`). Before running locally, update the corresponding parameters or default paths in the scripts to match your machine's paths.

---

## 4. Usage Guide

### 4.0 Tactile Compression Evaluation

The compression evaluation module tests compression ratio and reconstruction quality (SSIM) under different quantization factors Q, providing guidance for selecting an appropriate `compress_q` for downstream classification tasks.

#### Multi-Q Sweep Evaluation
Run from the `1.TactileCompress_evaluation` directory:
```
python Compression_evaluation.py
```

**Script flow**:
- Load all frame data from `Obj_data` and `Gesture_data`
- Sweep Q from 1 to approximately 50,000 (1–10500 step=500 fine-grained; 10500–50500 step=5000 coarse-grained)
- For each Q: IWT compression → zlib entropy coding → decompression → reconstruction, record Compression Ratio (CR) and SSIM
- Save results to `compression_results.xlsx`

**Output**:
- `compression_results.xlsx` (fields: Sparsity_Q, CompressionRatio, SSIM)
- Can be used to plot Rate–Distortion curves and determine the optimal compression ratio meeting SSIM requirements

#### Single-Q Detailed Test
```
python main_compress.py
```

**Output**:
- Terminal: metrics table (compression/decompression time, original/compressed size, compression ratio, lossless flag, max error, RMSE, SSIM)
- `result/original_data.png`: Original frame heatmap
- `result/reconstructed_data_Q=xxxx.png`: Reconstructed frame heatmap

#### Q Factor Selection Guidelines
- Q ≈ 1: Near-lossless, compression ratio ~1–2×
- Q ≈ 1000–5000: Acceptable lossy range, significantly higher compression ratio, SSIM still > 0.95
- Q > 10000: High compression ratio, noticeable SSIM degradation; must trade off against downstream task accuracy
- The default `compress_q` values used in object/gesture training (2000 / 2001) were chosen based on these evaluation results

---

### 4.1 Object Recognition Task

#### Training
Run from the `2.Object recognition` directory:
```
python train.py --compress_q 2000 --train_log_dir ./result
```

**Output**:
- Best model: `result/Compress_Q=xxxx.pth`
- Training logs: `result/log`

#### Testing (accuracy + confusion matrix)
```
python test_accuracy_cm.py --compress_q 2000 --train_log_dir ./result --data_path <Obj_data_path>
```

**Output**:
- Terminal: accuracy, macro/weighted Precision-Recall-F1
- Confusion matrix figure: `result/cm_Qxxxx_Axxx.png`

#### t-SNE Visualization
```
python test_TSNE.py --compress_q 2000 --train_log_dir ./result
```

---

### 4.2 Gesture Recognition Task

#### Training
Run from the `3.Gesture recognition` directory:
```
python train.py --compress_q 2001 --train_log_dir ./result
```

**Output**:
- Best model: `result/Compress_Q=xxxx.pth`
- Training logs: `result/log`

#### Testing and Visualization
```
python test_TSNE.py --compress_q 2001 --train_log_dir ./result --data_path <Gesture_data_path> --test_ratio 0.3
```

Current `test_TSNE.py` logic:
- t-SNE uses the full dataset (to observe overall feature distribution)
- Accuracy and confusion matrix use the test subset from `random_split`

**Output**:
- t-SNE figure: `result/ts_Qxxxx_Dxx.png` and `.svg`
- Confusion matrix figure: `result/cm_Qxxxx_Axxx.png`
- Terminal: test accuracy

---

### 4.3 Pain Estimation Task

#### Training and Testing
Run from the `4.Pain_model` directory:
```
python train.py --train_log_dir ./result
```

**Script flow**:
- Fit GLM (Binomial) on the training subset
- Compute predictions on the test subset and report R²
- Save prediction results to `prediction_results.xlsx`
- Save scatter plot to `test_result.png`

#### Result Visualization
```
python test_violinplot.py
```

**Output**:
- Reads `prediction_results.xlsx`
- Generates and saves `Tz_V1.svg`

---

## 5. Reproducibility Recommendations

1. Fix random seeds first (scripts already have a `seed` parameter).
2. Compression evaluation: run `Compression_evaluation.py` first to obtain the Q–CR–SSIM relationship table, then choose `compress_q` based on accuracy requirements.
3. Ensure training and testing use the same `compress_q` and the same model file.
4. Report final accuracy on an independent test subset; do not evaluate classification metrics directly on the full dataset.
5. Use separate result directories for different tasks to avoid overwriting model files with the same name.

---

## 6. FAQ

**1) Cannot find data files**
- Verify whether `data_path` or the script's default path has been updated to your local real path.

**2) Cannot load model**
- Check whether `compress_q` matches the value used during training.
- Check whether the corresponding `Compress_Q=xxxx.pth` exists under `train_log_dir`.

**3) Multi-GPU errors**
- The code defaults to `ngpu=4` and uses `DataParallel`.
- For single-GPU environments, change `ngpu` to 1, or adjust to the number of available GPUs.

**4) How to choose compression factor Q**
- Larger Q yields a higher compression ratio but greater reconstruction distortion. Refer to the CR–SSIM curve output by `Compression_evaluation.py` for specific values.
- Q=1 is near-lossless (compression ratio ~1–2×); Q=1000–5000 is lossy but SSIM remains high (>0.95); Q>10000 shows significant distortion.
- Object recognition defaults to `compress_q=2000`; gesture recognition defaults to `compress_q=2001`. Both are empirically optimized values.

---

## 7. Recommended Execution Order

1. Prepare data paths and verify directory structure.
2. (Optional) Run `Compression_evaluation.py` to sweep Q factors and determine the target compression ratio vs. SSIM trade-off.
3. Run the corresponding task's `train.py` (classification tasks require `--compress_q`).
4. Run the test script (for classification tasks, prioritize test-subset metrics).
5. Run t-SNE or violin plot scripts for visualization analysis.
