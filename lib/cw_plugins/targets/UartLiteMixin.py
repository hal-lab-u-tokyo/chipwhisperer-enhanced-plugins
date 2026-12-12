###
#   Copyright (C) 2026 University of Tsukuba
#   
#   File:          /lib/cw_plugins/targets/UartLiteMixin.py
#   Project:       chipwhisperer-enhanced-plugins
#   Author:        Takuya Kojima in University of Tsukuba (tkojima@lila.cs.tsukuba.ac.jp)
#   Created Date:  08-12-2026 13:48:30
#   Last Modified: 09-12-2026 22:00:17
###

import re

import serial
from serial.tools import list_ports

from .utils import vivado_parse_uart_baudrate

class UartLiteMixin:
    """Add CW310 UART Lite support Mixin class for CW310 and VexRiscv_SCA targets."""

    # registeraddress map
    UART_STATUS_OFFSET = 0x08
    UART_CONTROL_OFFSET = 0x0C
    UART_RX_FIFO_FULL = 0x02
    UART_TX_FIFO_FULL = 0x08
    UART_RESET_FIFOS = 0x03

    def __init__(self):
        self.uart_serial = None
        self._uart_port_name = None
        super().__init__()

    def _con(self, scope=None, *, serial_port=None, **kwargs):
        """Open the CW310 serial port before starting the CPU."""
        if self.uart_serial is not None:
            raise RuntimeError("Disconnect before reopening the UART serial port")
        self._uart_port_name = serial_port
        try:
            return super()._con(scope, **kwargs)
        except BaseException:
            self._close_uart_serial()
            raise

    def _open_uart_serial(self, port, baudrate):
        self.uart_serial = serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1,
            write_timeout=1,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
        )

    def _detect_uart_port(self):
        serial_number = getattr(self._naeusb, "snum", None)
        # CW310 routes USART0 through the first CDC control interface (1).
        ports = [
            port.device for port in list_ports.comports()
            if (port.vid, port.pid) == (0x2B3E, 0xC310)
            and serial_number and port.serial_number
            and port.serial_number.casefold() == serial_number.casefold()
            and (
                re.search(r":[0-9]+\.1$", port.location or "")
                or re.search(r"\bMI_01\b", port.hwid or "", re.IGNORECASE)
            )
        ]
        if len(ports) != 1:
            raise RuntimeError(
                f"Could not identify a unique CW310 UART port for {serial_number!r} "
                f"(found {len(ports)}). Specify serial_port explicitly."
            )
        return ports[0]

    def _flush_serial(self):
        if self.uart_serial is None:
            if self._hwh_path is None:
                raise RuntimeError("Provide the CW310 UART Lite HWH file to determine the baud rate")
            baudrate = vivado_parse_uart_baudrate(self._hwh_path)
            port = self._uart_port_name
            if port is None:
                port = self._detect_uart_port()
            self._open_uart_serial(port, baudrate)
        self.fpga_write(self._uart_base() + self.UART_CONTROL_OFFSET, [self.UART_RESET_FIFOS])
        self.uart_serial.reset_input_buffer()
        self.uart_serial.reset_output_buffer()

    def _uart_base(self):
        uart = getattr(self.memmap, "axi_uartlite_0", None)
        if uart is None:
            raise RuntimeError("Provide the CW310 UART Lite HWH file with hwh_file")
        return uart.base

    def _uart_status(self):
        return int(self.fpga_read(self._uart_base() + self.UART_STATUS_OFFSET, 1)[0])

    def _serial_port(self):
        if self.uart_serial is None:
            raise RuntimeError("Connect with serial_port to use UART Lite from Python")
        return self.uart_serial

    # override methods for UART Lite instead of pseudo serial (axi buffer)
    def send_bytes(self, data):
        payload = bytes(data)
        if self._serial_port().write(payload) != len(payload):
            raise serial.SerialTimeoutException("Incomplete UART Lite write")

    def recv_bytes(self, length):
        """Wait until all requested bytes arrive, retrying empty serial reads."""
        if length < 0:
            raise ValueError("length must be nonnegative")
        data = self._serial_port().read(length)
        if len(data) < length:
            raise RuntimeError(f"Timeout waiting for {length} bytes from UART Lite (got {len(data)})")
        return data

    def get_send_buffer_bytes(self):
        """Return the bytes queued for transmission by the host port."""
        return self._serial_port().out_waiting

    def get_recv_buffer_bytes(self):
        """Return the bytes available to read from the host port."""
        return self._serial_port().in_waiting

    def is_send_buffer_empty(self):
        return self.get_send_buffer_bytes() == 0

    def is_recv_buffer_empty(self):
        return self.get_recv_buffer_bytes() == 0

    def is_send_buffer_full(self):
        """Check whether the FPGA RX FIFO is full (host to FPGA)."""
        return bool(self._uart_status() & self.UART_RX_FIFO_FULL)

    def is_recv_buffer_full(self):
        """Check whether the FPGA TX FIFO is full (FPGA to host)."""
        return bool(self._uart_status() & self.UART_TX_FIFO_FULL)

    def dis(self):
        try:
            return super().dis()
        finally:
            self._close_uart_serial()

    def _close_uart_serial(self):
        port = self.uart_serial
        self.uart_serial = None
        if port is not None:
            port.close()
