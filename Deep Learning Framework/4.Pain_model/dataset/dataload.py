# -*- coding: utf-8 -*-
"""
Load data
==============
**Author**: `zhibin Li`
"""
# Create the dataset  Load sensor data
# Sensor serial data reading
# python dataset/dataload.py
####################################################################
import os
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt


class Gesture_Dataset(Dataset):
    """ sensors dataset.

    path: ./pain0-1
            ./T1 # Different experiments
            ./T2 # Different experiments
            ...

    Parameters
    ----------
    === HDF5 File Structure ===


    """

    def __init__(self, root_dir='./Alldata/'):

        # get all pain level paths [0, 0.25, 0.5, 0.75, 1]
        self.pain_path = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])

        # save sensor data and joints data path
        self.frame_paths = []  # save data path

        # Traverse all experiments
        for pain_deg in self.pain_path:
            pain_path = os.path.join(root_dir, pain_deg)

            # /root/data/usr/Zhibin/15.96x96_skins/Alldata/Pain_data/0
            self.experiments_path = sorted([d for d in os.listdir(pain_path) if
                                     os.path.isdir(os.path.join(pain_path, d))])
            # ['T1', 'T2', 'T3', 'T4']

            for exp in self.experiments_path:
                senor_path = os.path.join(pain_path, exp, "Pressure_sensor.h5")

                if os.path.exists(senor_path):
                    with h5py.File(senor_path, 'r') as f:
                        Sensor1 = f['Sensor1']  # (n,24,24)
                        Sensor2 = f['Sensor2']
                        pressure_Length = len(Sensor1)

                    sync_frames = pressure_Length

                    for frame_idx in range(sync_frames):
                        self.frame_paths.append({
                            "frame_index": frame_idx,
                            "senor_path": senor_path,
                            "pain_deg": float(pain_deg),
                        })
                else:
                    print('The data path does not exist')

        self.len = len(self.frame_paths)  # sensor length
        print('Total frame length: ', self.len)

    def __len__(self):  # dataset length
        return self.len

    def __getitem__(self, index):  # index get

        frame_info = self.frame_paths[index]
        frame_index = frame_info["frame_index"]
        senor_path = frame_info["senor_path"]
        pain_deg = frame_info["pain_deg"]

        # 1. Open sensor HDF5 file
        with h5py.File(senor_path, 'r') as f:
            # Get datasets
            Sensor1_dataset = f['Sensor1']  # (n,24,24)
            Sensor2_dataset = f['Sensor2']
            # Read frame at frame_index
            Sensor1_frame = Sensor1_dataset[frame_index]
            Sensor2_frame = Sensor2_dataset[frame_index]
            # <class 'numpy.ndarray'> (24, 24)

        max_presure = max(np.max(Sensor1_frame), np.max(Sensor2_frame))
        activated_num = max(np.sum(Sensor1_frame > 400), np.sum(Sensor2_frame > 400))

        # Compute gradients (y-direction, x-direction)
        gy, gx = np.gradient(Sensor1_frame)
        # Gradient magnitude
        G1 = np.sqrt(gx ** 2 + gy ** 2)
        # Max gradient
        max_G1 = np.max(G1)

        # Compute gradients (y-direction, x-direction)
        gy, gx = np.gradient(Sensor2_frame)
        # Gradient magnitude
        G2 = np.sqrt(gx ** 2 + gy ** 2)
        # Max gradient
        max_G2 = np.max(G2)

        max_gradient = max(max_G1, max_G2)

        if (activated_num == 0):
            activated_num = 400

        sensor_feature = np.array([max_presure, activated_num, max_gradient])
        pain_deg = np.array(pain_deg)

        return sensor_feature, pain_deg


if __name__ == '__main__':
    Data = Gesture_Dataset(root_dir='/root/data/usr/Zhibin/15.96x96_skins/Alldata/Pain_data')
    dataset_length = Data.__len__()
    print(Data.__len__())

    sensordata, lable = Data.__getitem__(10500)
