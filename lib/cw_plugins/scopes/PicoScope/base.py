from cw_plugins.scopes.base import ScopeBase, TriggerMode
import math
import ctypes
from numbers import Real
import numpy as np
import pypicosdk as psdk
import time

from abc import abstractmethod

class PicoScopeBase(ScopeBase):
    """
        Shared block acquisition for PicoScope 3000E and 6000E.
    """

    slope_map = {
        TriggerMode.EDGE_RISE: psdk.TRIGGER_DIR.RISING,
        TriggerMode.EDGE_FALL: psdk.TRIGGER_DIR.FALLING,
        TriggerMode.EDGE_ANY:  psdk.TRIGGER_DIR.RISING_OR_FALLING,
    }

    @staticmethod
    def supported_resolutions():
        return (8, 10)

    @staticmethod
    def _needs_channel_restore():
        return False

    @abstractmethod
    def _create_device(self):
        raise NotImplementedError

    coupling_map = {
        "AC": psdk.COUPLING.AC,
        "DC": psdk.COUPLING.DC,
    }

    # Ten vertical divisions: the bipolar range peak spans five divisions.
    scale_map = {
        0.010 / 5: psdk.RANGE.mV10,
        0.020 / 5: psdk.RANGE.mV20,
        0.050 / 5: psdk.RANGE.mV50,
        0.100 / 5: psdk.RANGE.mV100,
        0.200 / 5: psdk.RANGE.mV200,
        0.500 / 5: psdk.RANGE.mV500,
        1.0 / 5: psdk.RANGE.V1,
        2.0 / 5: psdk.RANGE.V2,
        5.0 / 5: psdk.RANGE.V5,
        10.0 / 5: psdk.RANGE.V10,
        20.0 / 5: psdk.RANGE.V20,
    }
    SAMPLING_RATE_REL_TOL = 0.01

    def _channel_voltage_settings(self, scale, offset):
        """Common for trigger and trace channel configuration. Returns (range, offset) for the SDK."""
        scale = self.decode_voltage(scale)
        offset = self.decode_voltage(offset)
        for supported_scale, supported_range in self.scale_map.items():
            if math.isclose(scale, supported_scale, rel_tol=1e-12, abs_tol=0):
                voltage_range = supported_range
                break
        else:
            raise ValueError(
                f"Unsupported scale {scale!r}; supported V/div values: {list(self.scale_map)}"
            )
        # The shared offset is the input voltage at the range center.
        # PicoSDK instead specifies the voltage added before digitization.
        return voltage_range, -float(offset)

    def __init__(self, timeout=5000, serial_number=None, **kwargs):
        """Open a specific serial number, or the first available device."""
        # PicoScope does not use VISA resource, so do not call ScopeBase.__init__().
        self.timeout = timeout
        self._closed = False

        if "resource" in kwargs:
            kwargs.pop("resource")  # ignore; PicoScope does not use VISA

        # actual device is created in subclasses, which may require additional arguments
        self.scope = self._create_device()
        self.scope.open_unit(serial_number=serial_number, resolution=psdk.RESOLUTION._8BIT)

        # keep scope setting state for reapplying
        self.resolution = 8
        self._channel_settings = {}
        self._trigger_settings = None
        self._trace_configured = False

        # Default sampling rate. 
        # The actual timebase is resolved when the trace channel is configured.
        # 1.25 GS/s is safely configured for all PicoScope 3000E and 6000E models
        self._sampling_rate = 1.25e9
        self.requested_sampling_rate = None
        self.timebase = None

        # default capture window: 3000 samples, no pre-trigger, 0 delay
        self.samples = 3000
        self.pre_trig_percent = 0
        self._period = (3000, "samples")
        self._delay = (0, "seconds")
        self._capture_samples = 3000
        self._trace_slice = slice(0, 3000)

        # default channels
        self.trace_channel = psdk.CHANNEL.A
        self.trigger_channel = psdk.CHANNEL.B

        # default units
        self.output_unit = "v"
        self.time_unit = "ns"

        self.last_channel_buffer = None
        self.last_time_axis = None
        self.last_trace = None
        self.last_raw_trace = None
        self._adc_buffers = None
        

    def close(self):
        if getattr(self, "_closed", False):
            return
        try:
            self.scope.close_unit()
        except Exception as e:
            print(f"PicoScope close ignored: {e}")
        self._closed = True

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # setting state handlers
    def _invalidate_acquisition(self):
        """Invalidate the current trace accquisition state due to changing """
        self.timebase = None
        self._adc_buffers = None
        self.last_channel_buffer = None

    def _resolve_timebase(self):
        """Resolve the timebase and actual rate for the enabled channels."""
        rate = self.requested_sampling_rate
        if rate is None:
            # use default sampling rate if none was requested
            rate = self._sampling_rate

        timebase = self.scope.sample_rate_to_timebase(
            sample_rate=rate / 1e9,
            unit=psdk.SAMPLE_RATE.GSPS,
        )

        actual_rate = self.scope.get_actual_sample_rate()
        if (not math.isfinite(actual_rate) or actual_rate <= 0
                or not math.isclose(actual_rate, rate,
                                    rel_tol=self.SAMPLING_RATE_REL_TOL, abs_tol=0)):
            raise RuntimeError(
                f"PicoScope sampling rate differs from requested rate by more than "
                f"{self.SAMPLING_RATE_REL_TOL:.0%}: requested {rate:g} S/s, "
                f"actual {actual_rate:g} S/s"
            )

        return timebase, actual_rate

    def _configure_timebase(self):
        """Commit the timebase after checking the trace acquisition length."""
        self.timebase = None
        timebase, actual_rate = self._resolve_timebase()
        samples, delay = self._capture_window(actual_rate)
        required_samples = samples + max(delay, 0)

        max_samples = ctypes.c_uint64()
        # Query the limit with a one-sample request. The SDK can reject an
        # oversized request before returning maxSamples.
        get_timebase = self.scope._get_attr_function("GetTimebase")
        status = get_timebase(
            self.scope.handle, ctypes.c_uint32(timebase), ctypes.c_uint64(1),
            None, ctypes.byref(max_samples), ctypes.c_uint64(0),
        )
        if status != 0:
            raise RuntimeError(f"PicoSDK GetTimebase returned status {status:#x}")
        if required_samples > max_samples.value:
            raise ValueError(
                f"Capture requires {required_samples} samples per channel, but "
                f"only {max_samples.value} are available at {self.resolution} bits"
            )

        self.timebase = timebase
        self._sampling_rate = actual_rate

    def get_num_channels(self):
        #The second number of the model number represents the number of channels. e.g. 4 for 3418E.
        num = self.scope.get_unit_info(psdk.UNIT_INFO.PICO_VARIANT_INFO)
        return int(num[1])

    def is_triggered(self):
        """
        Not used for PicoScope block captures.
        Capture completion is handled by capture().
        """
        return 0

    def get_sampling_rate(self):
        return self._sampling_rate

    def set_sampling_rate(self, rate):
        """Set the requested rate and revalidate an existing capture window."""

        # At this point, just storing the requested rate. The actual timebase is resolved when the trace channel is configured.
        self.requested_sampling_rate = self.decode_sampling_rate(rate)
        self._invalidate_acquisition()
        # samping rate affects the time base
        # If the trace channel is already configured, reconfigure the timebase to validate the new rate.
        if self._trace_configured:
            self._configure_timebase()

    def set_resolution(self, bits):
        """Set the device resolution and revalidate the current acquisition."""
        supported = self.supported_resolutions()
        if isinstance(bits, bool) or bits not in supported:
            raise ValueError(f"resolution must be one of {supported} bits")
        if bits != self.resolution:
            self._apply_resolution(bits)
        if self._trace_configured:
            # resolution affects maximum sampling rate and max samples
            # so reveri
            self._configure_timebase()
        elif self.requested_sampling_rate is not None and self._channel_settings:
            _, self._sampling_rate = self._resolve_timebase()

    def _apply_resolution(self, resolution):
        # acquisition setting is affected by resolution change, so invalidate the current acquisition
        self._invalidate_acquisition()
        sdk_resolution = getattr(psdk.RESOLUTION, f"_{int(resolution)}BIT")
        self.scope.set_device_resolution(sdk_resolution)
        self.resolution = resolution

        if self._needs_channel_restore():
            for channel, settings in self._channel_settings.items():
                self.scope.set_channel(channel=channel, **settings)
        if self._trigger_settings is not None:
            channel, threshold, direction = self._trigger_settings
            self.scope.set_simple_trigger(
                channel=channel, threshold=threshold, direction=direction, delay=0,
            )

    def config_trigger_channel(
        self,
        channel,
        scale,
        offset,
        mode,
        threshold=None,
        # Optional parameters for PicoScope configuration
        coupling="DC",
        probe_scale=10.0,
    ):
        """Set a GND-referenced threshold in V, accepting voltage strings.

        None selects one division above the range center (offset + scale).
        probe_scale is the probe attenuation (1 for 1:1, 10 for 10:1 (default)).
        scale selects the input range as V/div over ten divisions, independently
        of probe_scale. offset is the input range center voltage; threshold
        refers to the probe tip and is scaled by the SDK.
        """
        if channel not in self.channel_map:
            raise ValueError(f"Channel {channel} is out of range")

        if (isinstance(probe_scale, bool) or not isinstance(probe_scale, Real)
                or not math.isfinite(probe_scale) or probe_scale < 1):
            raise ValueError("probe_scale must be a finite attenuation factor >= 1")

        scale = self.decode_voltage(scale)
        offset = self.decode_voltage(offset)
        threshold = self.decode_voltage(offset + scale if threshold is None else threshold)
        voltage_range, analog_offset = self._channel_voltage_settings(
            scale, offset)
        direction = self.slope_map[mode]

        pico_ch = self.channel_map[channel]
        self._invalidate_acquisition()

        self._set_channel(
            pico_ch,
            coupling=self.coupling_map[coupling],
            range=voltage_range,
            offset=analog_offset,
            probe_scale=probe_scale,
        )

        self.scope.set_simple_trigger(channel=pico_ch, threshold=threshold * 1000,
                                      direction=direction, delay=0)
        self.trigger_channel = pico_ch
        self._trigger_settings = (pico_ch, threshold * 1000, direction)
        if self._trace_configured:
            self._configure_timebase()

    def config_trace_channel(
        self,
        channel,
        scale,
        offset,
        period,
        delay=0,
        # Optional parameters for PicoScope configuration
        coupling="AC"
    ):
        """Set the capture window relative to the trigger.

        period accepts seconds or a unit string, including sample counts.
        delay additionally accepts percentages of period; negative values
        select pre-trigger samples. Positive delays are captured and trimmed.
        The capture length is checked using the actual sample rate.
        scale is V/div for ten divisions and must match a supported range
        peak divided by five. offset is the range center voltage in V.
        scale and offset also accept voltage strings.
        Voltage output uses mV for ranges below +/-1 V, otherwise V;
        output_unit records the selected unit. Raw ADC output is unaffected.
        """
        if channel not in self.channel_map:
            raise ValueError(f"Channel {channel} is out of range")

        voltage_range, analog_offset = self._channel_voltage_settings(scale, offset)

        duration = self.decode_time(period)
        start = self.decode_time(delay, allow_percent=True)
        if duration[0] <= 0:
            raise ValueError("period must be positive")
        if start[1] == "percent" and start[0] < -100:
            raise ValueError("delay cannot precede the capture window by more than period")

        self._invalidate_acquisition()

        pico_ch = self.channel_map[channel]
        self._set_channel(
            pico_ch,
            coupling=self.coupling_map[coupling],
            range=voltage_range,
            offset=analog_offset,
        )

        self.trace_channel = pico_ch
        self._period = duration
        self._delay = start
        self.output_unit = "mv" if self.decode_voltage(scale) * 5 < 1 else "v"
        self._trace_configured = True
        self._configure_timebase()
        if coupling == "AC":
            # Channel settings reach the hardware at RunBlock. Apply them
            # once here, before real captures, and let AC coupling settle.
            try:
                self._run_block_capture(1, 0)
                time.sleep(1)
            except Exception:
                self.timebase = None
                raise
            finally:
                self.scope.stop()

    def _set_channel(self, channel, **settings):
        self.scope.set_channel(channel=channel, **settings)
        self._channel_settings[channel] = settings


    def _run_block_capture(self, samples, pre_samples):
        # psospaRunBlock and ps6000aRunBlock expect uint64 sample counts and a double* for
        # timeIndisposedMs. pyPicoSDK 1.7.5 passes an int32* for the latter.
        # We do not need that estimate, so pass the documented NULL pointer.
        status = self.scope._call_attr_function(
            "RunBlock", self.scope.handle,
            ctypes.c_uint64(pre_samples), ctypes.c_uint64(samples - pre_samples),
            ctypes.c_uint32(self.timebase), None, ctypes.c_uint64(0), None, None,
        )
        if status != 0:
            raise RuntimeError(f"PicoSDK RunBlock returned status {status:#x}")

    def _capture_window(self, sample_rate):
        duration, unit = self._period
        count = duration * sample_rate if unit == "seconds" else duration
        delay, unit = self._delay
        if unit == "seconds":
            delay *= sample_rate
        elif unit == "percent":
            delay *= count / 100
        if delay < -count:
            raise ValueError("Negative delay must not exceed period")
        samples = round(count)
        if samples < 1:
            raise ValueError("period must span at least one sample")
        return samples, round(delay)

    def _resolve_capture_window(self):
        self.samples, delay_samples = self._capture_window(self._sampling_rate)
        trim = max(delay_samples, 0)
        self._capture_samples = self.samples + trim
        self.pre_trig_percent = max(-delay_samples, 0) * 100 / self.samples
        self._trace_slice = slice(trim, trim + self.samples)

    def arm(self):
        if self.timebase is None:
            raise RuntimeError(
                "PicoScope timebase is not configured. "
                "Call set_sampling_rate() then config_trace_channel() before arm()."
                )
        self._resolve_capture_window()
        self.last_trace = None
        self.last_raw_trace = None
        self.last_time_axis = None
        if self._adc_buffers is None:
            self._adc_buffers = self.scope.set_data_buffer_for_enabled_channels(
                self._capture_samples
            )
        self.last_channel_buffer = self._adc_buffers
        pre_samples = round(self._capture_samples * self.pre_trig_percent / 100)
        self._run_block_capture(self._capture_samples, pre_samples)

    def _read_block(self):
        # pyPicoSDK 1.7.5 passes a 32-bit sample-count pointer.
        # Both psospaGetValues and ps6000aGetValues expect uint64_t *.
        samples = ctypes.c_uint64(self._capture_samples)
        overflow = ctypes.c_int16()
        status = self.scope._call_attr_function(
            "GetValues", self.scope.handle, ctypes.c_uint64(0), ctypes.byref(samples),
            ctypes.c_uint64(1), ctypes.c_uint32(psdk.RATIO_MODE.RAW),
            ctypes.c_uint64(0), ctypes.byref(overflow),
        )
        if status != 0:
            raise RuntimeError(f"PicoSDK GetValues returned status {status:#x}")
        self.scope.over_range = overflow.value
        self.scope.is_over_range()
        return samples.value

    def _wait_until_ready(self):
        ready = ctypes.c_int16()
        deadline = time.monotonic() + self.timeout / 1000
        while True:
            self.scope._call_attr_function(
                "IsReady", self.scope.handle, ctypes.byref(ready)
            )
            if ready.value:
                return
            if time.monotonic() >= deadline:
                self.last_channel_buffer = None
                self.scope.stop()
                raise TimeoutError(f"PicoScope capture timed out after {self.timeout} ms")
            time.sleep(0.001)

    def capture(self, poll_done=False):
        if self.last_channel_buffer is None:
            raise RuntimeError("PicoScope is not armed. Call arm() before capture().")
        try:
            self._wait_until_ready()
            actual_samples = self._read_block()

            # Keep driver-owned buffers registered across captures; return
            # snapshots so the next acquisition cannot overwrite old traces.
            self.last_channel_buffer = {
                ch: buffer[:actual_samples].copy()
                for ch, buffer in self._adc_buffers.items()
            }

            raw_trace = self.last_channel_buffer[self.trace_channel].copy()

            if self.output_unit == "mv":
                self.last_channel_buffer = self.scope.adc_to_mv(
                    self.last_channel_buffer
                )
            elif self.output_unit == "v":
                self.last_channel_buffer = self.scope.adc_to_volts(
                    self.last_channel_buffer
                )
            else:
                raise ValueError(
                    f"Unsupported output unit: {self.output_unit}"
                )

            self.last_time_axis = self.scope.get_time_axis(
                self.timebase,
                self._capture_samples,
                pre_trig_percent=self.pre_trig_percent,
                ratio=0,
                unit=self.time_unit,
            )[:actual_samples]
            
            self.last_trace = self.last_channel_buffer[self.trace_channel]
            self.last_raw_trace = raw_trace
            return False

        except Exception as e:
            print(
                f"PicoScope capture failed: {type(e).__name__}: {e} "
                f"(samples={self.samples}, timebase={self.timebase}, "
                f"trace_channel={self.trace_channel}, output_unit={self.output_unit})"
            )
            return True

    def get_last_trace(self, as_int=False):
        """Return raw ADC counts if as_int, otherwise voltage.

        Both representations preserve the same capture window. output_unit
        records v or mv, selected from the configured trace range, and does
        not affect raw counts.
        """
        if self.last_trace is None:
            return None

        if as_int:
            return self.last_raw_trace[self._trace_slice]

        return np.asarray(self.last_trace)[self._trace_slice]

    def get_last_time_axis(self):
        if self.last_time_axis is None:
            return None
        return self.last_time_axis[self._trace_slice]
    
