# This code was made and tested based on 3418E.

import pypicosdk as psdk

from .base import PicoScopeBase


class PicoScope3000E(PicoScopeBase):
    """PicoScope 3000E series oscilloscope."""

    channel_map = {
        "A": psdk.CHANNEL.A,
        "B": psdk.CHANNEL.B,
        "C": psdk.CHANNEL.C,
        "D": psdk.CHANNEL.D,
    }

    def _create_device(self):
        return psdk.psospa()
