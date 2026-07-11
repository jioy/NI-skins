# -*- coding: utf-8 -*-
"""
Load data
==============
**Author**: `zhibin Li`
"""
# Create the dataset  Load sensor data
# Sensor and joints data reading
# python dataset/dataload.py
####################################################################
import os
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt


class Grasp_Dataset(Dataset):
    """ sensors dataset.

    path: ./Object1-10
            ./T1 # Different experiments
            ./T2 # Different experiments
            ...

    Parameters
    ----------
    === HDF5 File Structure ===


    """

    def __init__(self, root_dir='./Alldata/'):

        # get all obj path
        objects_path = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        self.obj_path = sorted(objects_path, key=lambda x: int(x.split('.')[0]))

        print('Objects:', self.obj_path)
        # ['1.Tennis', '2.Mouse', '3.Milk', '4.Banana',]

        # save sensor data and joints data path
        self.frame_paths = []  # save data path

        # Traverse all experiments
        for obj in self.obj_path:
            # ['1.Tennis', '2.Mouse', '3.Milk', '4.Banana']
            obj_path = os.path.join(root_dir, obj)

            # /root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data/1.Tennis
            self.experiments_path = sorted([d for d in os.listdir(obj_path) if
                                     os.path.isdir(os.path.join(obj_path, d))])
            # ['T1', 'T2', 'T3', 'T4']

            for exp in self.experiments_path:
                senor_path = os.path.join(obj_path, exp, "Pressure_sensor.h5")

                if os.path.exists(senor_path):
                    with h5py.File(senor_path, 'r') as f:
                        # Read dataset length from 'Data frame'
                        Datasets = f['Data frame']
                        pressure_Length = len(Datasets)

                    for frame_idx in range(pressure_Length):
                        self.frame_paths.append({
                            "frame_index": frame_idx,
                            "senor_path": senor_path,
                            "senor_lable": int(obj.split('.')[0]) - 1,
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
        senor_lable = frame_info["senor_lable"]

        # 1. Open sensor HDF5 file
        with h5py.File(senor_path, 'r') as f:
            # Get dataset
            dataset = f['Data frame']
            # Read frame at frame_index
            sensor_frame = dataset[frame_index]
            # <class 'numpy.ndarray'> (N,N)

        sensor_frame = np.array(sensor_frame)
        senor_lable = np.array(senor_lable)

        if sensor_frame.shape == (48, 48):
            padded = np.zeros((96, 96), dtype=sensor_frame.dtype)
            padded[:48, :48] = sensor_frame
            sensor_frame = padded

        return sensor_frame, senor_lable


if __name__ == '__main__':
    Data = Grasp_Dataset(root_dir='/root/data/usr/Zhibin/15.96x96_skins/Alldata/Obj_data')
    dataset_length = Data.__len__()
    print(Data.__len__())

    sensordata, lable = Data.__getitem__(60)
