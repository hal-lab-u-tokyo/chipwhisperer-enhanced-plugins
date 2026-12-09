###
#   Copyright (C) 2026 University of Tsukuba
#   
#   File:          /lib/cw_plugins/targets/utils.py
#   Project:       chipwhisperer-enhanced-plugins
#   Author:        Takuya Kojima in University of Tsukuba (tkojima@lila.cs.tsukuba.ac.jp)
#   Created Date:  20-10-2026 15:55:40
#   Last Modified: 20-10-2026 20:09:13
###


import xml.etree.ElementTree as ET
from enum import Enum

class ParseError(Exception):
    pass

class MemoryRange():
    def __init__(self, base, high):
        self._base = base
        self._high = high

    def getSize(self):
        return self._high - self._base + 1

    @property
    def base(self):
        return self._base

    @property
    def high(self):
        return self._high

    def __str__(self):
        return f"MemoryRange({self._base:X}, {self._high:X}) Size: {self.getSize()//1024}KB"


class MemoryMap():
    def __init__(self):
        self._key_names = []

    def add_range(self, name, base, high):
        setattr(self, name, MemoryRange(base, high))
        self._key_names.append(name)

    def get(self, name):
        return getattr(self, name)

    def getModules(self):
        return iter(self._key_names)

def vivado_parse_memmap(hwh_file, module_name):
    root = ET.parse(hwh_file).getroot()
    modules = root.find("MODULES")
    if modules is None:
        raise ParseError("<MODULES> Tag not found")
    for module in modules.findall("MODULE"):
        if module.get("FULLNAME") == module_name:
            interface = module
            break
    else:
        raise ParseError(f"<MODULE> Tag associated with {module_name} is not found")
    memmap_element = interface.find("MEMORYMAP")
    if memmap_element is None:
        raise ParseError("<MEMORYMAP> Tag not found")
    memmap = MemoryMap()
    for mem in memmap_element.findall("MEMRANGE"):
        name = mem.get("INSTANCE")
        base_value_str = mem.get("BASEVALUE")
        try:
            if base_value_str.startswith("0x"):
                base_value = int(base_value_str, 16)
            else:
                base_value = int(base_value_str)
            high_value_str = mem.get("HIGHVALUE")
            if high_value_str.startswith("0x"):
                high_value = int(high_value_str, 16)
            else:
                high_value = int(high_value_str)
        except ValueError:
            raise ParseError("Invalid address value")

        memmap.add_range(name, base_value, high_value)

    return memmap

class MemoryConfig(Enum):
    UNKNOWN = "unknown"
    SPLIT_BRAM = "split-bram"
    UNIFIED_BRAM = "unified-bram"
    DDR = "ddr"


def vivado_parse_memory_config(hwh_file):
    """Return the VexRiscv memory configuration described by an HWH file."""
    memmap = vivado_parse_memmap(hwh_file, "/VexRiscv_Core_0")
    modules = set(memmap.getModules())
    if {"axi_imem_ctrl", "axi_dmem_ctrl"} <= modules:
        return MemoryConfig.SPLIT_BRAM
    if "axi_unified_ram_ctrl" in modules:
        return MemoryConfig.UNIFIED_BRAM
    if "mig_7series_1" in modules:
        return MemoryConfig.DDR
    return MemoryConfig.UNKNOWN


def vivado_parse_clk_freq(hwh_file, clock_name):
    root = ET.parse(hwh_file).getroot()
    ports = root.find("EXTERNALPORTS")
    if ports is None:
        raise ParseError("<EXTERNALPORTS> Tag not found")
    for port in ports.findall("PORT"):
        if port.get("NAME") == clock_name:
            freq_str = port.get("CLKFREQUENCY")
            if freq_str is None:
                raise ParseError(f"CLKFREQUENCY attribute not found for clock {clock_name}")
            try:
                freq = float(freq_str)
            except ValueError:
                raise ParseError(f"Invalid CLKFREQUENCY value for clock {clock_name}")
            return freq

    raise ParseError(f"<PORT> Tag associated with clock {clock_name} is not found")


def vivado_parse_uart_baudrate(hwh_file, module_name="/axi_uartlite_0"):
    """Return the UART Lite baud rate configured in the Vivado design."""
    root = ET.parse(hwh_file).getroot()
    param = root.find(
        f"./MODULES/MODULE[@FULLNAME='{module_name}']/PARAMETERS/PARAMETER[@NAME='C_BAUDRATE']"
    )
    if param is None:
        raise ParseError(f"C_BAUDRATE not found for {module_name} in {hwh_file}")
    value = param.get("VALUE", "")
    try:
        baudrate = int(value)
    except ValueError as exc:
        raise ParseError(f"Invalid C_BAUDRATE {value!r} for {module_name}") from exc
    if baudrate <= 0:
        raise ParseError(f"C_BAUDRATE must be positive for {module_name}, got {baudrate}")
    return baudrate

