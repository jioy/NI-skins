"""
2D Sensor Array Mapping Application
====================================
Real-time 2D heatmap visualization for a 96x96 tactile sensor array.
Displays pressure data received via dual serial ports as a color-mapped
image with grid overlay using PyQtGraph.

Features:
    - Dual-serial-port data acquisition (COM4 + COM17)
    - Real-time 2D heatmap rendering with colormap
    - Data logging to CSV files
    - Multi-process data acquisition and filtering pipeline
    - Row/column defect correction and temporal flicker suppression

Usage:
    python plot_robot.py
"""

import sys
import csv
import time
import multiprocessing

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtWidgets
from PyQt5.QtCore import QTimer, QRectF
from PyQt5.QtGui import QIcon
from PyQt5.QtSerialPort import QSerialPort, QSerialPortInfo
from PyQt5.QtWidgets import QMessageBox

import lib.usb_get as usb_get
from lib.ui import Ui_Form


class Plot2D(QtWidgets.QWidget, Ui_Form):
    """Main application window for 2D sensor array visualization.

    Inherits from QWidget and the auto-generated Ui_Form to provide
    a GUI for real-time 2D heatmap visualization of 96x96 tactile
    sensor data from dual USB-connected sensor arrays.

    Attributes:
        com: QSerialPort instance for serial communication.
        w: GraphicsLayoutWidget for 2D image rendering.
        img: ImageItem representing the sensor heatmap.
        usbdata: USB_DataDecode instance managing the data pipeline.
    """

    # Sensor array dimensions
    SENSOR_ROWS = 96
    SENSOR_COLS = 96

    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowIcon(QIcon('lib/image.png'))
        self.setWindowTitle('2D Tactile Sensor Map')

        # --- Serial port setup ---
        self.com = QSerialPort()
        self.port_check()

        # --- Initialize UI button connections ---
        self._init_connections()

        # --- Create 2D image viewport ---
        pg.setConfigOption('background', 'w')
        pg.setConfigOption('foreground', 'k')

        self.w = pg.GraphicsLayoutWidget()
        self.w.show()
        self.w.setWindowTitle('2D Sensor Heatmap')
        view = self.w.addViewBox()

        # Lock aspect ratio so pixels are always square
        view.setAspectLocked(True)

        # Create image item with 'r' (reverse) border for visibility
        self.img = pg.ImageItem(border='r')
        view.addItem(self.img)

        # Set initial view bounds
        view.setRange(QRectF(0, 0, 700, 700))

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
        self.usbdata.GUI_order.put('stop')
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

        Creates a timestamped CSV file under ./lib/data_save/ and
        starts or stops the logging timer.
        """
        button_state = self.savedata_button.text()
        timestamp = time.strftime('%Y-%m-%d %H-%M-%S', time.localtime())
        self.savepath = f'./lib/data_save/{timestamp}_sensor.csv'

        if button_state == 'Start Save':
            self._init_csv(self.savepath)
            self.savedata_button.setText('Complete save')
            self._clear_queue(self.usbdata.sensor_save)
            self.usbdata.GUI_order.put('start')
            self.textBrowser_3.append('Recording started')
            self.timer_save.start(10)
        else:
            self.usbdata.GUI_order.put('stop')
            self.timer_save.stop()
            self.textBrowser_2.append('Save completed')
            self.textBrowser_3.append('Recording stopped')
            self.savedata_button.setText('Start Save')

    def _init_csv(self, filepath):
        """Write CSV header row for a new data file.

        Args:
            filepath: Path to the CSV file to initialize.
        """
        n_sensors = self.SENSOR_ROWS * self.SENSOR_COLS
        headers = ['timestamp'] + [f'sensor{i}' for i in range(1, n_sensors + 1)]
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    def _write_csv(self, rows):
        """Append sensor data rows to the current CSV save file.

        Args:
            rows: List of [timestamp, *sensor_values] rows to write.
        """
        with open(self.savepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(rows)
        self.sensor = []

    def save_timer(self):
        """Periodic save timer callback.

        Collects buffered data from the sensor save queue and writes
        to disk when the buffer reaches 20 frames.
        """
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
        self.textBrowser_2.append(timestamp)

        # Drain the sensor save queue
        res = []
        while self.usbdata.sensor_save.qsize() > 0:
            res.append(self.usbdata.sensor_save.get())

        self.sensor = self.sensor + res
        if len(self.sensor) >= 20:
            print('Saving data to disk...')
            rows = []
            for ts, sensor_data in self.sensor:
                rows.append([ts] + sensor_data.reshape(-1).tolist())
            self._write_csv(rows)

    # ------------------------------------------------------------------
    # Real-time 2D plot update
    # ------------------------------------------------------------------

    def update_plot(self):
        """Update the 2D heatmap image with the latest sensor frame.

        Called at ~100 Hz by the QTimer. Retrieves the most recent
        reconstructed image from the data pipeline and updates the
        PyQtGraph ImageItem.
        """
        self.image, self.ave_value = self.usbdata.image_construct.get(True)
        self._clear_queue(self.usbdata.image_construct)

        # Rotate 90° clockwise for correct orientation
        self.image = np.rot90(self.image, k=-1)

        self.img.setImage(self.image)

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
    multiprocessing.freeze_support()
    app = QtWidgets.QApplication(sys.argv)
    window = Plot2D()
    window.show()
    sys.exit(app.exec_())