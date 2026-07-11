"""
USB Data Acquisition and Decoding Module (3D Sensor Array)
===========================================================
Handles serial-port communication with a 48x48 tactile sensor array,
decoding the binary protocol, performing image reconstruction, and
optionally saving data to HDF5 files.

Architecture:
    Three subprocesses run in parallel:
    1. Message_decode  — reads raw bytes from the serial port
    2. usb_decode      — parses binary frames into a 48x48 pressure matrix
    3. image_reconstructed — resizes and rotates the matrix into a
       display-ready image for the GUI

Classes:
    USB_Connect     — low-level serial I/O and protocol framing
    USB_DataDecode  — high-level orchestrator that spawns subprocesses
"""

import os
import sys
import struct
import time
import multiprocessing
from multiprocessing import Queue

import numpy as np
import serial
import cv2
import h5py
import keyboard
from PIL import Image


# ---------------------------------------------------------------------------
# USB_Connect  —  low-level serial communication and data decoding
# ---------------------------------------------------------------------------

class USB_Connect:
    """Low-level USB/serial communication handler (400 Hz refresh rate).

    Manages serial port connection, binary protocol framing
    (header: 0xBBBB, footer: 0xBBBB), and raw data decoding.

    Attributes:
        coefficient: Load ratio calibration factor read from coefficient.txt.
        com: PySerial Serial instance.
    """

    def __init__(self):
        super().__init__()

        # Read calibration coefficient from config file
        with open('./lib/coefficient.txt') as f:
            coefficient_data = f.readlines()

        # File format: line 0 is header comment, line 1 is the value
        # e.g. ['Load ratio parameter:\\n', '3']
        self.coefficient = float(coefficient_data[1])
        print(f'Load ratio coefficient: {self.coefficient}')

    # ------------------------------------------------------------------
    # Serial protocol framing
    # ------------------------------------------------------------------

    def Message_decode(self, data_flag, com):
        """Read raw binary frames from the serial port (blocking loop).

        Protocol:
            - Frame starts with 2-byte header: 0xBB 0xBB
            - Data payload: (2304+2)*2 bytes
            - Frame ends with 2-byte footer: 0xBB 0xBB

        Args:
            data_flag: Queue into which valid frames are placed.
            com: Serial port name (e.g. 'COM3').
        """
        try:
            self.com = serial.Serial(com, 2000000)
            print(f'Serial port [{com}] connected successfully.')
        except Exception as e:
            print(f'Serial error: {e}')
            print('Hardware serial port failure — exiting.')
            sys.exit(0)

        while True:
            # Wait for 2-byte frame header (0xBB 0xBB)
            dd = self.com.read(1)
            if dd == b'\xbb':
                if self.com.read(1) != b'\xbb':
                    continue
            else:
                continue

            while True:
                data = self.com.read((2304 + 2) * 2)

                # Validate header and footer
                if data[0:2] != b'\xaa\xaa' or data[-2:] != b'\xbb\xbb':
                    print('Frame error: header/footer mismatch')
                    break

                data_flag.put(data)

    def sendMessage(self, message):
        """Send a text message over the serial connection."""
        self.tcp_client.write(message.encode(encoding='utf-8'))

    def closeClient(self):
        """Close the serial port."""
        self.com.close()
        print('Serial port closed.')

    @staticmethod
    def clear_Queue(q):
        """Drain all items from a multiprocessing Queue.

        Args:
            q: A multiprocessing.Queue instance.
        """
        while q.qsize() > 0:
            q.get()

    # ------------------------------------------------------------------
    # Image reconstruction helpers
    # ------------------------------------------------------------------

    def get_image(self):
        """Load and preprocess the joint reference image.

        Reads the hand/joint template image, converts to RGB, resizes
        to 600x600, and creates binary white/black masks for later
        sensor-to-anatomy mapping.
        """
        image_dir = r'./lib/AI/joint2.png'
        self.joint = Image.open(image_dir)
        self.joint = self.joint.convert('RGB')
        self.joint = self.joint.resize((600, 600))
        self.joint = self.joint.rotate(270)  # Rotate 90° CCW

        self.joint_h = self.joint.convert('L')  # Grayscale for masking
        self.joint = np.asarray(self.joint)
        self.joint_h = np.asarray(self.joint_h)

        # Sensor coordinate mapping for left half (A) of the hand
        self.coord_A = [
            [53, 147], [120, 147], [190, 147],
            [27, 206], [88, 206], [153, 206], [217, 206],
            [28, 264], [88, 264], [153, 264], [217, 264],
            [25, 320], [87, 320], [153, 320], [220, 320],
            [32, 376], [93, 376], [158, 376], [224, 376],
            [42, 430], [104, 430], [169, 430], [234, 430],
            [68, 486], [137, 486], [208, 486],
        ]

        # Sensor coordinate mapping for right half (B) of the hand
        self.coord_B = [
            [403, 147], [477, 147], [550, 147],
            [374, 206], [442, 206], [512, 206], [575, 206],
            [375, 264], [444, 264], [510, 264], [575, 264],
            [368, 320], [435, 320], [507, 320], [570, 320],
            [362, 376], [428, 376], [497, 376], [563, 376],
            [352, 430], [419, 430], [487, 430], [552, 430],
            [362, 486], [435, 486], [508, 486],
        ]

        # Build white (foreground) and black (background) masks
        self.white = np.zeros((600, 600, 3))
        self.black = np.zeros((600, 600, 3))
        for w in range(600):
            for h in range(600):
                if self.joint_h[w, h] == 255:
                    self.white[w, h, :] = 0
                    self.black[w, h, :] = 255
                else:
                    self.white[w, h, :] = 1
                    self.black[w, h, :] = 0

    def image_reconstructed(self, data_z, image_construct):
        """Continuously reconstruct display images from sensor data.

        Reads 48x48 pressure matrices from ``data_z``, resizes via
        nearest-neighbor interpolation, and pushes the result to
        ``image_construct`` for the GUI to consume.

        Args:
            data_z: Queue receiving raw [matrix, flag] pairs.
            image_construct: Queue receiving [image, 0] display frames.
        """
        while True:
            get_z = data_z.get(True)[0]  # Block until new data arrives
            self.clear_Queue(data_z)

            sensor_z = get_z
            sensor_z = np.rot90(sensor_z, k=-1)  # Rotate 90° clockwise
            sensor_z = np.flip(sensor_z, axis=0)

            # Resize 48x48 -> 48x48 (pass-through with coefficient scaling)
            sensor = cv2.resize(
                sensor_z * self.coefficient,
                (48, 48),
                interpolation=cv2.INTER_NEAREST,
            )

            image_construct.put([sensor, 0])

    # ------------------------------------------------------------------
    # HDF5 file I/O
    # ------------------------------------------------------------------

    def savefile_int(self, save_path):
        """Initialize HDF5 files for data recording.

        Creates three HDF5 files under ``save_path``:
            - Pressure_sensor.h5  (datasets: Time, Data frame)
            - UWB.h5              (placeholder)
            - Depth image.h5      (placeholder)

        Args:
            save_path: Directory path for the output HDF5 files.
        """
        self.file_names = [
            f'{save_path}/Pressure_sensor.h5',
            f'{save_path}/UWB.h5',
            f'{save_path}/Depth image.h5',
        ]

        # Pressure sensor file — extensible datasets
        file_name = self.file_names[0]
        with h5py.File(file_name, 'w') as hf:
            hf.create_dataset('Time', shape=(0,), maxshape=(None,), dtype='f')
            hf.create_dataset(
                'Data frame', shape=(0, 48, 48),
                maxshape=(None, 48, 48), dtype='uint16',
            )

    # ------------------------------------------------------------------
    # Baseline calibration
    # ------------------------------------------------------------------

    def init_data(self, data_flag):
        """Compute per-sensor baseline offsets from 30 initial frames.

        Collects 30 frames, then takes the maximum value per channel
        as the baseline (used for background subtraction).

        Args:
            data_flag: Queue from which raw frames are read.

        Returns:
            List of 2304 baseline values, one per sensor channel.
        """
        init_data_buffer = [0] * 2304
        data_buffer = {n: [] for n in range(2304)}

        for _ in range(30):
            udp_data = data_flag.get(True)

            for i in range(0, 2304):
                data_analysis = struct.unpack(
                    '<h', udp_data[2 + i * 2: 4 + i * 2],
                )  # Little-endian 16-bit signed
                data_decode = data_analysis[0]
                data_buffer[i].append(data_decode)

        for i in range(2304):
            init_data_buffer[i] = np.max(data_buffer[i])

        return init_data_buffer

    # ------------------------------------------------------------------
    # Main decode loop (runs in a subprocess)
    # ------------------------------------------------------------------

    def usb_decode(self, data_flag, data_out, data_z, GUI_order):
        """Decode raw USB frames into 48x48 pressure matrices (blocking loop).

        Performs:
            1. Baseline subtraction using pre-computed ``init_data``
            2. Thresholding (values < 60 → 0)
            3. Reshaping flat 2304-byte array → 48×48 matrix
            4. Optional HDF5 data logging (controlled via GUI_order)

        Args:
            data_flag: Queue of raw binary frames from Message_decode.
            data_out: Queue for timestamped save-data output.
            data_z: Queue for [matrix, flag] display frames.
            GUI_order: Queue for start/stop commands from the GUI.
        """
        data_buffer = [0] * 2304
        send_savedata = np.zeros(2304 + 1)
        sensor_z = np.zeros((48, 96))

        self.send_flag = 0
        start_time = time.time()

        # Compute baseline from 30 initial frames
        init_data = self.init_data(data_flag)

        while True:
            udp_data = data_flag.get(True)

            for i in range(0, 2304):
                data_analysis = struct.unpack(
                    '<h', udp_data[2 + i * 2: 4 + i * 2],
                )
                data_decode = data_analysis[0] - init_data[i]
                send_savedata[i + 1] = data_decode

                # Noise gate: discard sub-threshold readings
                if data_decode < 60:
                    data_decode = 0
                data_buffer[i] = data_decode

            sensor_z = np.reshape(data_buffer, (48, 48))
            data_z.put([sensor_z, 0])

            # ----------------------------------------------------------
            # Data-saving logic (controlled by GUI via GUI_order queue)
            # ----------------------------------------------------------
            if not GUI_order.empty():
                get_flag, save_path = GUI_order.get()
                if get_flag == 'start':
                    self.clear_Queue(data_out)
                    self.savefile_int(save_path)
                    start_time = time.time()
                    self.send_flag = 1
                if get_flag == 'stop':
                    elapsed = time.time() - start_time
                    print(f'Recording duration: {elapsed:.2f}s')
                    self.send_flag = 0

            if self.send_flag == 1:
                timestamp = time.time()

                # Append to HDF5 pressure sensor dataset
                with h5py.File(self.file_names[0], 'a') as hf:
                    time_dataset = hf['Time']
                    data_dataset = hf['Data frame']

                    current_length = time_dataset.shape[0]
                    new_length = current_length + 1
                    time_dataset.resize((new_length,))
                    data_dataset.resize((new_length, 48, 48))

                    time_dataset[current_length] = timestamp
                    data_dataset[current_length, :] = sensor_z


# ---------------------------------------------------------------------------
# USB_DataDecode  —  high-level orchestrator
# ---------------------------------------------------------------------------

class USB_DataDecode:
    """High-level data pipeline orchestrator.

    Spawns and manages three subprocesses:
        1. ``thread_getMessage``       — serial port reader
        2. ``thread_usbdecode``        — binary frame parser
        3. ``thread_image_construct``  — image reconstruction for GUI

    Communication between processes uses multiprocessing.Queue channels:
        data_flag, data_out, data_z, image_construct, GUI_order.
    """

    def __init__(self, com):
        super().__init__()

        self.com_num = com

        # --- Inter-process communication queues ---
        self.data_flag = Queue()       # Raw USB frames
        self.data_out = Queue()        # Parsed data output
        self.data_z = Queue()          # Pressure matrices for display
        self.image_construct = Queue() # Reconstructed display images
        self.GUI_order = Queue()       # Control commands from GUI

        # --- Shared USB handler instance ---
        self.T = USB_Connect()

        # --- Subprocess 1: serial port reader ---
        self.thread_getMessage = multiprocessing.Process(
            target=self.T.Message_decode,
            args=(self.data_flag, self.com_num),
        )

        # --- Subprocess 2: binary frame decoder ---
        self.thread_usbdecode = multiprocessing.Process(
            target=self.T.usb_decode,
            args=(self.data_flag, self.data_out,
                  self.data_z, self.GUI_order),
        )

        # --- Subprocess 3: image reconstruction ---
        self.thread_image_construct = multiprocessing.Process(
            target=self.T.image_reconstructed,
            args=(self.data_z, self.image_construct),
        )

        print(f'Main process PID: {os.getpid()}')
        self.thread_getMessage.start()
        self.thread_usbdecode.start()
        self.thread_image_construct.start()

    def close_usb(self):
        """Gracefully terminate all subprocesses."""
        for thread in [
            self.thread_getMessage,
            self.thread_usbdecode,
            self.thread_image_construct,
        ]:
            thread.terminate()
            thread.join()
        print('All subprocesses terminated.')

    def save(self):
        """Placeholder save trigger."""
        print('Save triggered.')

    def key_monitoring(self):
        """Monitor keyboard hotkeys (e.g. 'c' to trigger save)."""
        keyboard.add_hotkey('c', self.save())
        keyboard.wait()


if __name__ == '__main__':
    usb = USB_DataDecode('COM3')
