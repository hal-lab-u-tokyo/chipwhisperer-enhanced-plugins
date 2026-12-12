###
#   Copyright (C) 2026 University of Tsukuba
#   
#   File:          /lib/cw_plugins/targets/SakuraShellAESExamples.py
#   Project:       chipwhisperer-enhanced-plugins
#   Author:        Takuya Kojima in University of Tsukuba (tkojima@lila.cs.tsukuba.ac.jp)
#   Created Date:  13-07-2024 15:38:26
#   Last Modified: 29-11-2026 15:07:04
###


from .SakuraXShell import SakuraXShellBase
from .AES128RTLMixin import AES128RTLMixin
from .AES128HLSMixin import AES128HLSMixin
# from Crypto.Cipher import AES
# from .utils import vivado_parse_memmap, ParseError
# import warnings
# from pathlib import Path

# import random

# from abc import ABCMeta

class SakuraXShellExampleAES128BitRTL(AES128RTLMixin, SakuraXShellBase):
    def __init__(self):
        super().__init__()
    
    @staticmethod
    def getPlatformName():
        return "sakura-x"

    @staticmethod
    def isBsfileSupported():
        return False

    @staticmethod
    def hasUsbTrigger():
        return False
    

class SakuraXShellExampleAES128BitHLS(AES128HLSMixin, SakuraXShellBase):
    def __init__(self):
        super().__init__()

    @staticmethod
    def getPlatformName():
        return "sakura-x"

    @staticmethod
    def isBsfileSupported():
        return False

