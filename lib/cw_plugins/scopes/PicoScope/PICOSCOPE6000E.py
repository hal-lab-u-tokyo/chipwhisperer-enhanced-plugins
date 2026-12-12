import ctypes
import time

import pypicosdk as psdk

from .base import PicoScopeBase


class PicoScope6000E(PicoScopeBase):
    """PicoScope 6000E series oscilloscope, including the FlexRes 6426E."""

    _IDLE, _PRE_TRIGGER, _WAITING_FOR_TRIGGER = 0, 1, 2

    @staticmethod
    def supported_resolutions():
        return (8, 10, 12)

    @staticmethod
    def _needs_channel_restore():
        # ps6000a requires reapplying enabled channels after resolution changes.
        return True

    @property
    def channel_map(self):
        # The SDK rejects channel and resolution combinations unavailable
        # on the connected model when configuring the timebase.
        return {
            chr(ord("A") + index): getattr(psdk.CHANNEL, chr(ord("A") + index))
            for index in range(self.get_num_channels())
        }

    def _create_device(self):
        return psdk.ps6000a()

    def arm(self):
        super().arm()
        if self._trigger_settings is None:
            return

        # capture_trace sends the target command as soon as arm() returns.
        # RunBlock can return while the scope is still acquiring pre-trigger samples.
        state = ctypes.c_int32()
        deadline = time.monotonic() + self.timeout / 1000
        while True:
            status = self.scope._call_attr_function(
                "GetScopeState", self.scope.handle, ctypes.byref(state)
            )
            if status != 0:
                raise RuntimeError(f"ps6000aGetScopeState returned status {status}")
            if state.value == self._WAITING_FOR_TRIGGER:
                return
            if state.value not in (self._IDLE, self._PRE_TRIGGER):
                self.scope.stop()
                raise RuntimeError(f"PicoScope 6000E triggered before arm() completed (state={state.value})")
            if time.monotonic() >= deadline:
                self.scope.stop()
                raise TimeoutError(f"PicoScope 6000E did not arm within {self.timeout} ms")
            time.sleep(0.001)
