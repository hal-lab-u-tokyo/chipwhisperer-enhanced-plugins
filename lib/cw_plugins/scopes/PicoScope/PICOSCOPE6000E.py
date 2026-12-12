import ctypes
import time

import pypicosdk as psdk

from .base import PicoScopeBase


class PicoScope6000E(PicoScopeBase):
    """PicoScope 6000E series oscilloscope, including the FlexRes 6426E."""

    supported_resolutions = (8, 10, 12)

    _IDLE, _PRE_TRIGGER, _WAITING_FOR_TRIGGER = 0, 1, 2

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

    def config_trigger_channel(
        self, channel, scale, offset, mode, threshold=None,
        coupling="DC", probe_scale=10.0,
    ):
        trigger = (channel, scale, offset, mode, threshold, coupling, probe_scale)
        super().config_trigger_channel(*trigger)
        self._trigger_config = trigger
        if self.resolution is not None and self.requested_sampling_rate is not None:
            self._configure_timebase()

    def _set_resolution(self, resolution):
        super()._set_resolution(resolution)
        # ps6000a requires channels to be configured again after a resolution change.
        # The common code configures the trace channel next and then sets the timebase.
        trigger = getattr(self, "_trigger_config", None)
        if trigger is not None:
            super().config_trigger_channel(*trigger)

    def _run_block_capture(self, samples, pre_samples):
        status = super()._run_block_capture(samples, pre_samples)
        if status != 0:
            raise RuntimeError(f"ps6000aRunBlock returned status {status}")

    def arm(self):
        super().arm()
        if getattr(self, "_trigger_config", None) is None:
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

    def _read_block(self):
        # pyPicoSDK's get_values() waits indefinitely and passes a 32-bit
        # sample-count pointer, while ps6000aGetValues expects uint64_t *.
        ready = ctypes.c_int16()
        deadline = time.monotonic() + self.timeout / 1000
        while not ready.value:
            self.scope._call_attr_function(
                "IsReady", self.scope.handle, ctypes.byref(ready)
            )
            if ready.value:
                break
            if time.monotonic() >= deadline:
                self.scope.stop()
                raise TimeoutError(f"PicoScope 6000E capture timed out after {self.timeout} ms")
            time.sleep(0.001)

        samples = ctypes.c_uint64(self._capture_samples)
        overflow = ctypes.c_int16()
        status = self.scope._call_attr_function(
            "GetValues", self.scope.handle, ctypes.c_uint64(0), ctypes.byref(samples),
            ctypes.c_uint64(1), ctypes.c_uint32(psdk.RATIO_MODE.RAW),
            ctypes.c_uint64(0), ctypes.byref(overflow),
        )
        if status != 0:
            raise RuntimeError(f"ps6000aGetValues returned status {status}")
        self.scope.over_range = overflow.value
        self.scope.is_over_range()
        return samples.value
