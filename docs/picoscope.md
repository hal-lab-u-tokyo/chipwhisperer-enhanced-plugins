# PicoScope

Currently, this plugin supports the PicoScope 3000E series and 6000E series via the `pypicosdk` Python package.
That package depends on the backend PicoScope drivers.
Install the native PicoScope drivers for your device and operating system as well as this package's Python dependencies.
Please follow the official installation instructions [page](https://www.picotech.com/library/knowledge-bases/oscilloscopes/pypicosdk-get-started).

## `PicoScope3000E` wrapper class
The wrapper uses the `psospa` backend.
Connect directly through the SDK using `PicoScope3000E()`.
The VISA `Oscilloscope(visaAddr)` factory does not open PicoScope devices.
Use `PicoScope3000E(timeout=5000)` to set the capture completion timeout in milliseconds. On timeout, `capture()` stops the acquisition and returns `True`.
If multiple PicoScope devices are connected, please specify the corresponding serial number with `PicoScope3000E(serial_number="<serial_number>")` to open the correct device.

## `PicoScope6000E` wrapper class
The wrapper uses the `ps6000a` backend.
Similar to the 3000E series, connect directly through the SDK using `PicoScope6000E()`.
`timeout` and `serial_number` arguments are also available for this class.


## API Overview
Most of the API is shared with [the VISA oscilloscope wrapper](visa_scope.md), but some methods have been modified to accommodate the PicoScope's unique features. The following methods are available:

- `set_resolution(bits)` sets the device-wide ADC resolution. The 3000E series supports 8 and 10 bits.
On the 6000E series, 10- and 12-bit modes are available only on FlexRes models. Fixed-resolution models operate at 8 bits.
The device opens at 8 bits by default.
To select a different resolution for a new acquisition, it is recommended to call `set_resolution()` before configuring the sampling rate and channels.
With an existing capture configuration, changing resolution revalidates the requested sampling rate and total acquisition length against the new limits.

- `set_sampling_rate(rate)` stores the requested rate. Once the trace channel is configured, changing the rate immediately revalidates the capture window.

- `config_trigger_channel(channel, scale, offset, mode, threshold=None, coupling="DC", probe_scale=10.0)`: Configures the specified channel as the trigger channel with the given vertical scale, offset, trigger mode, and other optional parameters.
The first three arguments (`channel`, `scale`, and `offset`) match `config_trace_channel()`.
The `mode` argument is an enum of type `TriggerMode`, which can be one of the following: `EDGE_RISE`, `EDGE_FALL`, or `EDGE_ANY`.

The PicoScope SDK only accepts voltage range instead of V/div.
However, considering 10 vertical divisions of PicoScope software, the wrapper converts V/div to voltage range by multiplying by 5.
PicoScope cannot detect the probe attenuation factor, so the wrapper by default assumes a 10:1 probe. The `probe_scale` argument allows you to specify the actual probe attenuation factor (1:1 or 10:1) for the trigger channel.

- `config_trace_channel(channel, scale, offset, period, delay=0, coupling="AC")` configures the trace channel and capture window.
The first three arguments (`channel`, `scale`, and `offset`) match `config_trigger_channel()`.
Unlike conventional oscilloscopes, the PicoScope SDK accepts limited range of offset values.
Therefore, AC coupling is generally recommended to avoid over-range measurements.
Call `set_sampling_rate()` before configuring the trace channel. The wrapper checks the total sample count, including any samples collected to cover a positive delay.
If the requested rate or length is unsupported, adjust it before arming again.

## Example usage


```python
import chipwhisperer as cw
from cw_plugins.scopes import TriggerMode
from cw_plugins.scopes.PicoScope import PicoScope3000E

scope = PicoScope3000E()
try:
    scope.set_resolution(10)
    scope.set_sampling_rate("1.25GS/s")
    scope.config_trigger_channel(
        "B", scale="1V", offset=0, mode=TriggerMode.EDGE_RISE,
        threshold="1V",
        # optional parameters peculiar to the PicoScope.
        coupling="DC", probe_scale=10.0,
    )
    scope.config_trace_channel(
        "A", scale="4mV", offset=0,
        period="3000samples", delay="-50%", coupling="AC",
    )

    # target is an already connected ChipWhisperer target.
    # trace = cw.capture_trace(scope, target, plaintext, key)

    ktp = cw.ktp.Basic()
    key = ktp.next_key()
    traceCount = 10
    project = cw.create_project("your project.cwp")
    for _ in range(traceCount):
        pt = ktp.next_text()
        target.loadInput(pt)
        trace = cw.capture_trace(scope, target, pt, key)
        if trace is None:
            print("Trace capture failed.")
            break
        else:
            project.traces.append(trace)

finally:
    scope.close()

```

