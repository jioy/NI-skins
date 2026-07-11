"""
3D Sensor Array Visualization Application
=========================================
Real-time 3D surface plot visualization for a 48x48 tactile sensor array.
Displays pressure data received via serial port as a color-mapped 3D mesh
using PyQtGraph's OpenGL view.

Features:
    - Serial port auto-detection and connection
    - Real-time 3D surface rendering with colormap
    - Data logging to CSV files
    - Multi-process data acquisition pipeline

Usage:
    python plot_robot.py
"""

import sys
import csv
import time
import os

import numpy as np
import pyqtgraph.opengl as gl
import matplotlib.pyplot as plt
from PyQt5 import QtWidgets
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QIcon
from PyQt5.QtSerialPort import QSerialPort, QSerialPortInfo
from PyQt5.QtWidgets import QMessageBox

import lib.usb_get as usb_get
from lib.ui import Ui_Form


class Plot3D(QtWidgets.QWidget, Ui_Form):
    """Main application window for 3D sensor array visualization.

    Inherits from QWidget and the auto-generated Ui_Form to provide
    a GUI for real-time 3D visualization of 48x48 tactile sensor data.

    Attributes:
        com: QSerialPort instance for USB communication.
        w: GLViewWidget for 3D rendering.
        mesh: GLSurfacePlotItem representing the sensor surface.
        usbdata: USB_DataDecode instance managing the data pipeline.
    """

    # Map dimensions (48x48 sensor grid)
    MAP_LENGTH = 48

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowIcon(QIcon('lib/image.png'))
        self.setWindowTitle('3D Tactile Sensor Map')

        # --- Serial port setup ---
        self.com = QSerialPort()
        self.port_check()

        # --- Initialize UI button connections ---
        self._init_connections()

        # --- Create 3D OpenGL viewport ---
        self.w = gl.GLViewWidget()
        self.w.show()
        self.w.setWindowTitle('3D Map Visualization')
        self.w.setCameraPosition(distance=50, elevation=30, azimuth=45)
        self.w.setBackgroundColor('w')

        # --- Build 3D surface mesh ---
        self.z = np.random.normal(size=(self.MAP_LENGTH, self.MAP_LENGTH))
        self.x = np.linspace(-12, 12, self.MAP_LENGTH)
        self.y = np.linspace(-12, 12, self.MAP_LENGTH)

        # Colormap for pressure visualization ('Purples' — higher pressure = darker)
        self.cmap = plt.get_cmap('Purples')

        # Normalize Z values to [0, 1] for colormap mapping
        self.rgba_img = self.cmap(
            (self.z - self.z.min()) / (self.z.max() - self.z.min())
        )

        self.mesh = gl.GLSurfacePlotItem(
            x=self.x, y=self.y, z=self.z,
            colors=self.rgba_img, shader='shaded',
        )
        self.mesh.translate(-10, -10, 0)
        self.w.addItem(self.mesh)

        self.verticalLayout_graph.addWidget(self.w)

    # ------------------------------------------------------------------
    # Signal / Slot connections
    # ------------------------------------------------------------------

    def _init_connections(self):
        """Connect UI button signals to their handler methods."""
        self.open_button.clicked.connect(self.port_open)
        self.close_button.clicked.connect(self.port_close)
        self.start_measure_button.clicked.connect(self.start_measure)
        self.savedata_button.clicked.connect(self.save_data)
        self.quit_Button.clicked.connect(self.quit)

    # ------------------------------------------------------------------
    # Serial port management
    # ------------------------------------------------------------------

    def port_check(self):
        """Detect available serial ports and populate the combo box."""
        self.serialportnum.clear()
        port_list = QSerialPortInfo.availablePorts()
        if len(port_list) == 0:
            return
        for port in port_list:
            self.com.setPort(port)
            if self.com.open(QSerialPort.ReadWrite):
                self.serialportnum.addItem('    ' + port.portName())
                self.com.close()

    def port_open(self):
        """Open the selected serial port and start data acquisition.

        Initializes the USB data decode pipeline and starts the
        real-time plot update timer (10 ms interval).
        """
        port_name = self.serialportnum.currentText().strip()
        if port_name == 'None':
            QMessageBox.critical(self, 'Port Error', 'Please select a serial port!')
            return

        print(f'Opening serial port: {port_name}')

        # Initialize data pipeline
        self.usbdata = usb_get.USB_DataDecode(port_name)
        self.sensor = []

        # Real-time plot update timer (100 Hz)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(10)

        # Data save timer
        self.timer_save = QTimer()
        self.timer_save.timeout.connect(self.save_timer)

    def port_close(self):
        """Stop data acquisition and close the serial port."""
        self.usbdata.GUI_order.put(['stop', 0])
        self.timer_save.stop()
        self.sensor = []
        self.textBrowser_3.append('Stopped')
        print('Data acquisition stopped.')

    # ------------------------------------------------------------------
    # Measurement control
    # ------------------------------------------------------------------

    def start_measure(self):
        """Clear accumulated sensor data buffer."""
        self.sensor = []
        print('Data buffer cleared.')

    # ------------------------------------------------------------------
    # Data persistence
    # ------------------------------------------------------------------

    def save_data(self):
        """Toggle data saving on/off.

        Creates a timestamped directory under ./lib/data_save/ and
        starts or stops the CSV logging timer.
        """
        button_state = self.savedata_button.text()
        timestamp = time.strftime('%Y-%m-%d %H-%M-%S', time.localtime())

        if button_state == 'Start Save':
            save_dir = f'./lib/data_save/{timestamp}'
            os.makedirs(save_dir, exist_ok=True)
            self.savepath = save_dir
            self.textBrowser.append(self.savepath)

            self.savedata_button.setText('Complete save')
            self._clear_queue(self.usbdata.data_out)
            self.usbdata.GUI_order.put(['start', self.savepath])
            self.textBrowser_3.append('Recording started')
            self.timer_save.start(10)
        else:
            self.usbdata.GUI_order.put(['stop', 0])
            self.timer_save.stop()
            self.textBrowser_2.append('Save completed')
            self.textBrowser_3.append('Recording stopped')
            self.savedata_button.setText('Start Save')

    def save_data_init(self, filename):
        """Write CSV header row for a new data file.

        Args:
            filename: Path to the CSV file to initialize.
        """
        headers = ['timestamp'] + [f'sensor{i}' for i in range(1, 257)]
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def write_data(self, data):
        """Append sensor data rows to the current CSV save file.

        Args:
            data: List of rows to write, each row is a list of values.
        """
        with open(self.savepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(data)
        self.sensor = []

    def save_timer(self):
        """Periodic save timer callback.

        Collects buffered data from the USB decode queue and writes
        to disk when the buffer exceeds 20 frames.
        """
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        self.textBrowser_2.append(timestamp)

        buf_len = len(self.sensor)
        res = []
        while self.usbdata.data_out.qsize() > 0:
            res.append(self.usbdata.data_out.get())

        self.sensor = self.sensor + res
        if buf_len >= 20:
            print('Saving data to disk...')
            self.write_data(self.sensor)

    # ------------------------------------------------------------------
    # Real-time 3D plot update
    # ------------------------------------------------------------------

    def update_plot(self):
        """Update the 3D surface mesh with the latest sensor frame.

        Called at ~100 Hz by the QTimer. Retrieves the most recent
        reconstructed image from the data pipeline and applies it
        to the GLSurfacePlotItem.
        """
        self.image, self.ave_value = self.usbdata.image_construct.get(True)
        self._clear_queue(self.usbdata.image_construct)

        # Mirror left-right for correct spatial orientation
        self.image = np.fliplr(self.image)
        rgb_img = self.cmap(self.image)

        self.mesh.setData(z=self.image, colors=rgb_img)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clear_queue(q):
        """Drain all items from a multiprocessing Queue.

        Args:
            q: A multiprocessing.Queue instance.
        """
        while q.qsize() > 0:
            q.get()

    def quit(self):
        """Gracefully shut down: close USB, then exit the application."""
        try:
            self.usbdata.close_usb()
        except Exception:
            pass
        print('Application exiting.')
        app.quit()


def closehand():
    """Keyboard interrupt handler for clean shutdown."""
    print('Close signal received.')


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    window = Plot3D()
    window.show()
    sys.exit(app.exec_())
