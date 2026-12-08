###
#   Copyright (C) 2026 University of Tsukuba
#
#   File:          /lib/cw_plugins/targets/VexRiscvAESExamples.py
#   Project:       chipwhisperer-enhanced-plugins
#   Author:        Takuya Kojima in University of Tsukuba (tkojima@lila.cs.tsukuba.ac.jp)
#   Created Date:  15-07-2024 19:24:25
#   Last Modified: 08-12-2026 14:20:53
###

from logging import warning

from cw_plugins.targets.CW305Shell import CW305ShellBase
from cw_plugins.targets.CW310Shell import CW310ShellBase

from .SakuraXShell import SakuraXShellBase
from .AES128Mixin import AES128Mixin
from .VexRiscvMixin import VexRiscvMixin
from .UartLiteMixin import UartLiteMixin

from cw_plugins.targets.utils import vivado_parse_memory_config,MemoryConfig

import numpy as np

from pathlib import Path


class VexRiscvAESExample(AES128Mixin, VexRiscvMixin):
    CMD_SET_KEY 		= 0x11
    CMD_SET_PLAINTEXT	= 0x12
    CMD_ENCRYPT			= 0x13
    CMD_GET_CIPHERTEXT	= 0x14
    CMD_GET_DEBUG		= 0x15

    def __init__(self):
        super().__init__()
        self.program = None

    def loadEncryptionKey(self, key : bytes):
        self.registerEncryptionKey(key)
        buf = b""
        buf += self.CMD_SET_KEY.to_bytes(1, 'big')
        buf += key
        self.send_bytes(buf)

    def loadInput(self, plaintext : bytes):
        self.registerInput(plaintext)
        buf = b""
        buf += self.CMD_SET_PLAINTEXT.to_bytes(1, 'big')
        buf += plaintext
        self.send_bytes(buf)

    def go(self):
        buf = b""
        buf += self.CMD_ENCRYPT.to_bytes(1, 'big')
        self.send_bytes(buf)
        # wait response
        stat = self.recv_bytes(1)
        if stat[0] != 0:
            self.debug_print(stat)
            self.debug_print(self.readOutput(16))
            self.debug_print("\n")
            raise RuntimeError("Encryption failed")

    def readOutput(self):
            buf = b""
            buf += self.CMD_GET_CIPHERTEXT.to_bytes(1, 'big')
            self.send_bytes(buf)
            return np.frombuffer(self.recv_bytes(16), dtype=np.uint8).copy()


    def getMemoryConfig(self, kwargs):

        mem_config = MemoryConfig.UNKNOWN

        if "hwh_file" in kwargs and kwargs["hwh_file"] is not None:
            mem_config = vivado_parse_memory_config(kwargs["hwh_file"])

        if mem_config == MemoryConfig.UNKNOWN:
            warning("hwh_file is not specified or memory configuration is unknown. Defaulting to SPLIT_BRAM configuration.")
            mem_config = MemoryConfig.SPLIT_BRAM

        return mem_config


class SakuraXVexRiscvAESExample(VexRiscvAESExample, SakuraXShellBase):
    @staticmethod
    def isBsfileSupported():
        return False

    @staticmethod
    def getPlatformName():
        return "sakura-x"

    def _con(self, scope = None, masked = False, **kwargs):
        mem_config = self.getMemoryConfig(kwargs).value
        filename = f"aes_masked.{mem_config}.elf" if masked else f"aes_unmasked.{mem_config}.elf"

        self.program = Path(__file__).parent / "aes_soft" / self.getPlatformName() / filename

        super()._con(scope, program=self.program, **kwargs)




class CW305VexRiscvAESExample(VexRiscvAESExample, CW305ShellBase):
    @staticmethod
    def isBsfileSupported():
        return True

    @staticmethod
    def getPlatformName():
        return "cw305"

    def _con(self, scope = None, masked = False, **kwargs):
        mem_config = self.getMemoryConfig(kwargs).value
        filename = f"aes_masked.{mem_config}.elf" if masked else f"aes_unmasked.{mem_config}.elf"

        self.program = Path(__file__).parent / "aes_soft" / self.getPlatformName() / filename

        super()._con(scope, program=self.program, **kwargs)





class CW310VexRiscvAESExample(VexRiscvAESExample, CW310ShellBase):
    @staticmethod
    def isBsfileSupported():
        return True

    @staticmethod
    def getPlatformName():
        return "cw310"

    def _con(self, scope = None, masked = False, **kwargs):
        mem_config = self.getMemoryConfig(kwargs).value
        filename = f"aes_masked.{mem_config}.elf" if masked else f"aes_unmasked.{mem_config}.elf"

        self.program = Path(__file__).parent / "aes_soft" / self.getPlatformName() / filename

        super()._con(scope, program=self.program, **kwargs)






class CW310VexRiscvUartliteAESExample(UartLiteMixin, VexRiscvAESExample, CW310ShellBase):
    @staticmethod
    def isBsfileSupported():
        return True

    @staticmethod
    def getPlatformName():
        return "cw310-uartlite"

    def _con(self, scope = None, masked = False, **kwargs):
        mem_config = self.getMemoryConfig(kwargs).value
        filename = f"aes_masked.{mem_config}.elf" if masked else f"aes_unmasked.{mem_config}.elf"

        self.program = Path(__file__).parent / "aes_soft" / self.getPlatformName() / filename

        super()._con(scope, program=self.program, **kwargs)


