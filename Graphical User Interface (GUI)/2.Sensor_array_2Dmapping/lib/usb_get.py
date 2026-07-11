"""
USB Data Acquisition and Decoding Module (2D Sensor Array)
===========================================================
Handles dual-serial-port communication with two 48x96 tactile sensor
arrays (combined into one 96x96 image), decoding the binary protocol,
performing real-time filtering and image reconstruction.

Architecture:
    Four subprocesses run in parallel:
    1. Message_decode (×2) — reads raw bytes from the two serial ports
    2. usb_decode           — parses binary frames into 48x96 matrices
    3. image_reconstructed  — stitches, filters, color-maps, and
       overlays a grid onto the 96x96 pressure image for the GUI

Filtering pipeline (applied in image_reconstructed):
    1. Bad row/column detection and correction (dead pixel lines)
    2. Inter-frame flicker suppression (temporal blending)
    3. Salt-and-pepper impulse noise removal (median filter gate)

Classes:
    USB_Connect     — low-level serial I/O, protocol framing, filtering
    USB_DataDecode  — high-level orchestrator that spawns subprocesses
"""

import os
import sys
import struct
import time
import multiprocessing
from multiprocessing import Queue
import queue

import numpy as np
import serial
import cv2
import keyboard
from PIL import Image


# ---------------------------------------------------------------------------
# USB_Connect  —  low-level serial communication and data decoding
# ---------------------------------------------------------------------------

class USB_Connect:
    """Low-level USB/serial communication handler (400 Hz refresh rate).

    Manages dual serial port connections, binary protocol framing
    (header: 0xBBBB, footer: 0xBBBB), raw data decoding, and the
    real-time image filtering pipeline.

    Attributes:
        coefficient: Load ratio calibration factor read from coefficient.txt.
        comA: PySerial Serial instance for primary port.
    """

    def __init__(self):
        super().__init__()

        # Read calibration coefficient from config file
        with open('./lib/coefficient.txt') as f:
            coefficient_data = f.readlines()

        # File format: line 0 is header comment, line 1 is the value
        self.coefficient = float(coefficient_data[1])
        print(f'Load ratio coefficient: {self.coefficient}')

    # ------------------------------------------------------------------
    # Serial protocol framing
    # ------------------------------------------------------------------

    def Message_decode(self, data_flag, com):
        """Read raw binary frames from the serial port (blocking loop).

        Protocol:
            - Frame starts with 2-byte header: 0xBB 0xBB
            - Data payload: (4608+2)*2 bytes
            - Frame ends with 2-byte footer: 0xBB 0xBB

        Args:
            data_flag: Queue into which valid frames are placed.
            com: Serial port name (e.g. 'COM4').
        """
        try:
            self.comA = serial.Serial(com, 2000000)
            print(f'Serial port [{com}] connected successfully.')
        except Exception as e:
            print(f'Serial error: {e}')
            print('Hardware serial port failure — exiting.')
            sys.exit(0)

        while True:
            # Wait for 2-byte frame header (0xBB 0xBB)
            dd = self.comA.read(1)
            if dd == b'\xbb':
                if self.comA.read(1) != b'\xbb':
                    continue
            else:
                continue

            while True:
                data = self.comA.read((4608 + 2) * 2)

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

        # Sensor coordinate mapping for left half (A)
        self.coord_A = [
            [53, 147], [120, 147], [190, 147],
            [27, 206], [88, 206], [153, 206], [217, 206],
            [28, 264], [88, 264], [153, 264], [217, 264],
            [25, 320], [87, 320], [153, 320], [220, 320],
            [32, 376], [93, 376], [158, 376], [224, 376],
            [42, 430], [104, 430], [169, 430], [234, 430],
            [68, 486], [137, 486], [208, 486],
        ]

        # Sensor coordinate mapping for right half (B)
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

    # ------------------------------------------------------------------
    # Image reconstruction with filtering pipeline
    # ------------------------------------------------------------------

    def image_reconstructed(self, data_z, image_construct,
                            sensor_save, GUI_order):
        """Continuously reconstruct and filter display images from sensor data.

        This is the core real-time processing pipeline:

        1. **Stitching** — combines two 48×96 halves into one 96×96 image.
        2. **Row/column repair** — detects and interpolates dead pixel lines
           (unresponsive rows/columns).
        3. **Temporal flicker suppression** — blends flickering rows/columns
           with the previous frame to reduce visual noise.
        4. **Impulse noise removal** — replaces salt-and-pepper outliers
           with local median values.
        5. **Color mapping** — applies CIVIDIS colormap and grid overlay.

        Args:
            data_z: Queue receiving [matrix_A, matrix_B] pairs.
            image_construct: Queue receiving [image, 0] display frames.
            sensor_save: Queue for timestamped filtered frames (CSV logging).
            GUI_order: Queue for start/stop commands from the GUI.
        """
        self.get_image()
        self.value_based = 200

        sensor_z = np.zeros((96, 96))
        prev_sensor = None

        # Tuning parameters for temporal filtering
        flicker_blend_prev = 0.20   # Blend ratio: lower = more responsive
        high_motion_factor = 1.8     # Threshold multiplier for fast motion
        global_motion_ratio = 0.35   # Fraction of rows/cols changing = real motion

        send_flag = 0  # Data-saving flag

        while True:
            get_zA, get_zB = data_z.get(True)
            self.clear_Queue(data_z)

            # Stitch two 48x96 halves into one 96x96 image
            sensor_z[0:48, :] = get_zA
            sensor_z[48:, :] = get_zB

            # ----------------------------------------------------------
            # Step 1: Repair bad rows/columns (dead pixel lines)
            # ----------------------------------------------------------
            sensor_clean = sensor_z.astype(np.float32)
            global_mean = float(np.mean(sensor_clean)) + 1e-6

            # Row repair: detect rows that deviate significantly from neighbors
            row_ref = 0.5 * (
                np.roll(sensor_clean, 1, axis=0)
                + np.roll(sensor_clean, -1, axis=0)
            )
            row_dev = np.mean(np.abs(sensor_clean - row_ref), axis=1)
            row_mean = np.mean(sensor_clean, axis=1)
            row_thr = np.median(row_dev) + 3.0 * np.std(row_dev)
            bad_rows = (
                (row_dev > row_thr) | (row_mean < 0.15 * global_mean)
            )
            bad_rows[0] = False
            bad_rows[-1] = False
            sensor_clean[bad_rows, :] = row_ref[bad_rows, :]

            # Column repair: detect columns that deviate significantly
            col_ref = 0.5 * (
                np.roll(sensor_clean, 1, axis=1)
                + np.roll(sensor_clean, -1, axis=1)
            )
            col_dev = np.mean(np.abs(sensor_clean - col_ref), axis=0)
            col_mean = np.mean(sensor_clean, axis=0)
            col_thr = np.median(col_dev) + 3.0 * np.std(col_dev)
            bad_cols = (
                (col_dev > col_thr) | (col_mean < 0.15 * global_mean)
            )
            bad_cols[0] = False
            bad_cols[-1] = False
            sensor_clean[:, bad_cols] = col_ref[:, bad_cols]

            # ----------------------------------------------------------
            # Step 2: Inter-frame flicker suppression
            # ----------------------------------------------------------
            if prev_sensor is not None:
                delta = np.abs(sensor_clean - prev_sensor)
                row_jump = np.mean(delta, axis=1)
                col_jump = np.mean(delta, axis=0)

                row_jump_thr = np.median(row_jump) + 3.0 * np.std(row_jump)
                col_jump_thr = np.median(col_jump) + 3.0 * np.std(col_jump)

                flicker_rows = row_jump > row_jump_thr
                flicker_cols = col_jump > col_jump_thr

                # If many rows/columns change simultaneously, treat as
                # genuine motion rather than flicker (avoids motion blur)
                if np.mean(flicker_rows) > global_motion_ratio:
                    flicker_rows[:] = False
                if np.mean(flicker_cols) > global_motion_ratio:
                    flicker_cols[:] = False

                # Suppress only moderate jumps; let large jumps pass through
                blend_rows = (
                    flicker_rows
                    & (row_jump < high_motion_factor * row_jump_thr)
                )
                blend_cols = (
                    flicker_cols
                    & (col_jump < high_motion_factor * col_jump_thr)
                )

                curr_w = 1.0 - flicker_blend_prev
                prev_w = flicker_blend_prev

                sensor_clean[blend_rows, :] = (
                    curr_w * sensor_clean[blend_rows, :]
                    + prev_w * prev_sensor[blend_rows, :]
                )
                sensor_clean[:, blend_cols] = (
                    curr_w * sensor_clean[:, blend_cols]
                    + prev_w * prev_sensor[:, blend_cols]
                )

            # ----------------------------------------------------------
            # Step 3: Remove isolated impulse noise (salt-and-pepper)
            # ----------------------------------------------------------
            sensor_u16 = np.clip(sensor_clean, 0, 65535).astype(np.uint16)
            local_med = cv2.medianBlur(sensor_u16, 3).astype(np.float32)
            impulse_diff = np.abs(sensor_clean - local_med)
            impulse_thr = max(50.0, 4.0 * float(np.std(impulse_diff)))
            impulse_mask = impulse_diff > impulse_thr
            sensor_clean[impulse_mask] = local_med[impulse_mask]

            prev_sensor = sensor_clean.copy()

            # ----------------------------------------------------------
            # Data-saving logic
            # ----------------------------------------------------------
            if not GUI_order.empty():
                get_flag = GUI_order.get()
                if get_flag == 'start':
                    self.clear_Queue(sensor_save)
                    send_flag = 1
                if get_flag == 'stop':
                    send_flag = 0

            if send_flag == 1:
                timestamp = int(time.time())
                sensor_save.put([timestamp, sensor_clean.copy()])

            # ----------------------------------------------------------
            # Step 4: Resize and apply colormap
            # ----------------------------------------------------------
            sensor = cv2.resize(
                sensor_clean * self.coefficient,
                (640, 640),
                interpolation=cv2.INTER_NEAREST,
            )

            # Scale to 0-255 grayscale range
            sensor *= 255
            sensor = cv2.convertScaleAbs(sensor)

            # Anchor pixel at 255 to stabilize colormap range
            sensor[0, 0] = 255
            heat_img = cv2.applyColorMap(sensor, cv2.COLORMAP_CIVIDIS)
            # Convert BGR (OpenCV default) to RGB
            heat_img = cv2.cvtColor(heat_img, cv2.COLOR_BGR2RGB)

            # ----------------------------------------------------------
            # Step 5: Draw grid overlay (96x96 → 640x640)
            # ----------------------------------------------------------
            grid_size_x = 640 / 96
            grid_size_y = 640 / 96
            for i in [0, 97]:  # Outer boundary lines
                pos_x = int(round(i * grid_size_x))
                pos_y = int(round(i * grid_size_y))
                cv2.line(
                    heat_img, (pos_x, 0), (pos_x, 640),
                    color=(255, 0, 0), thickness=1,
                )
                cv2.line(
                    heat_img, (0, pos_y), (640, pos_y),
                    color=(255, 0, 0), thickness=1,
                )

            plotdata = heat_img
            image_construct.put([plotdata, 0])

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
            List of 4608 baseline values, one per sensor channel.
        """
        init_data_buffer = [0] * 4608
        data_buffer = {n: [] for n in range(4608)}

        for _ in range(30):
            udp_data = data_flag.get(True)

            for i in range(0, 4608):
                data_analysis = struct.unpack(
                    '<h', udp_data[2 + i * 2: 4 + i * 2],
                )  # Little-endian 16-bit signed
                data_decode = data_analysis[0]
                data_buffer[i].append(data_decode)

        for i in range(4608):
            init_data_buffer[i] = np.max(data_buffer[i])

        return init_data_buffer

    # ------------------------------------------------------------------
    # Main decode loop (runs in a subprocess)
    # ------------------------------------------------------------------

    def usb_decode(self, data_flagA, data_flagB, data_out,
                   data_z, GUI_order):
        """Decode raw USB frames from two serial ports into pressure matrices.

        Reads from two independent serial data queues (one per sensor half),
        performs baseline subtraction and thresholding, then pushes
        the stitched [matrix_A, matrix_B] pair to the image reconstruction
        pipeline.

        Args:
            data_flagA: Queue for raw frames from port A (COM4).
            data_flagB: Queue for raw frames from port B (COM17).
            data_out: Queue for timestamped save-data output.
            data_z: Queue for [matrix_A, matrix_B] pairs.
            GUI_order: Queue for start/stop commands from the GUI.
        """
        data_buffer = [0] * 4608
        send_savedata = np.zeros(4608 + 1)

        sensor_z_A = np.zeros((48, 96))
        sensor_z_B = np.zeros((48, 96))

        send_flag = 0
        start_time = time.time()

        # Compute baseline from 30 initial frames per port
        init_dataA = self.init_data(data_flagA)
        init_dataB = self.init_data(data_flagB)

        while True:
            # --- Port A (non-blocking) ---
            try:
                udp_data = data_flagA.get(block=False)

                for i in range(0, 4608):
                    data_analysis = struct.unpack(
                        '<h', udp_data[2 + i * 2: 4 + i * 2],
                    )
                    data_decode = data_analysis[0] - init_dataA[i]
                    send_savedata[i + 1] = data_decode

                    # Noise gate: discard sub-threshold readings
                    if data_decode < 40:
                        data_decode = 0
                    data_buffer[i] = data_decode

                sensor_z_A = np.reshape(data_buffer, (48, 96))
            except queue.Empty:
                pass

            # --- Port B (non-blocking) ---
            try:
                udp_data = data_flagB.get(block=False)

                for i in range(0, 4608):
                    data_analysis = struct.unpack(
                        '<h', udp_data[2 + i * 2: 4 + i * 2],
                    )
                    data_decode = data_analysis[0] - init_dataB[i]
                    send_savedata[i + 1] = data_decode

                    if data_decode < 40:
                        data_decode = 0
                    data_buffer[i] = data_decode

                sensor_z_B = np.reshape(data_buffer, (48, 96))
            except queue.Empty:
                pass

            data_z.put([sensor_z_A, sensor_z_B])


# ---------------------------------------------------------------------------
# USB_DataDecode  —  high-level orchestrator
# ---------------------------------------------------------------------------

class USB_DataDecode:
    """High-level data pipeline orchestrator for dual-sensor setup.

    Spawns and manages four subprocesses:
        1. ``thread_getMessageA``      — serial port reader (COM4)
        2. ``thread_getMessageB``      — serial port reader (COM17)
        3. ``thread_usbdecode``        — binary frame parser (dual-port)
        4. ``thread_image_construct``  — image reconstruction & filtering

    Communication between processes uses multiprocessing.Queue channels:
        data_flagA, data_flagB, data_out, data_z, image_construct,
        GUI_order, sensor_save.
    """

    def __init__(self, com):
        super().__init__()

        self.com_num = com

        # --- Inter-process communication queues ---
        self.data_flagA = Queue()       # Raw USB frames (port A)
        self.data_flagB = Queue()       # Raw USB frames (port B)
        self.data_out = Queue()         # Parsed data output
        self.data_z = Queue()           # Pressure matrices for display
        self.image_construct = Queue()  # Reconstructed display images
        self.GUI_order = Queue()        # Control commands from GUI
        self.sensor_save = Queue()      # Filtered frames for CSV logging

        # --- Shared USB handler instance ---
        self.T = USB_Connect()

        # --- Subprocess 1a: serial port reader (COM4) ---
        self.thread_getMessageA = multiprocessing.Process(
            target=self.T.Message_decode,
            args=(self.data_flagA, 'COM4'),
        )

        # --- Subprocess 1b: serial port reader (COM17) ---
        self.thread_getMessageB = multiprocessing.Process(
            target=self.T.Message_decode,
            args=(self.data_flagB, 'COM17'),
        )

        # --- Subprocess 2: binary frame decoder ---
        self.thread_usbdecode = multiprocessing.Process(
            target=self.T.usb_decode,
            args=(self.data_flagA, self.data_flagB,
                  self.data_out, self.data_z, self.GUI_order),
        )

        # --- Subprocess 3: image reconstruction with filtering ---
        self.thread_image_construct = multiprocessing.Process(
            target=self.T.image_reconstructed,
            args=(self.data_z, self.image_construct,
                  self.sensor_save, self.GUI_order),
        )

        print(f'Main process PID: {os.getpid()}')
        self.thread_getMessageA.start()
        self.thread_getMessageB.start()
        self.thread_usbdecode.start()
        self.thread_image_construct.start()

    def close_usb(self):
        """Gracefully terminate all subprocesses."""
        for thread in [
            self.thread_getMessageA,
            self.thread_getMessageB,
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
    usb = USB_DataDecode('COM4')