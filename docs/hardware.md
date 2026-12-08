# Supported Target Hardware

The plugins support the following target hardware for acquiring traces and controlling the target devices.
* [SAKURA-X/SASEBO-GIII sample design](#sakura-x-sasebo-giii-sample-design)
* [ESP32](#esp32_aes128)
* [SAKURA-X Shell](#sakura-x-shell)
* [CW305 Shell](#cw305-shell)
* [CW310 Shell](#cw310-shell)
* [VexRiscv_SCA on the shells](#vexriscv_sca)

All of the target hardware can be controlled with their corresponding target classes, which are derived from `TargetTemplate` in Chipwhisperer.
Therefore, it can be used in the same manner as the built-in target classes in Chipwhisperer like `cw.target`.


# SAKURA-X/SASEBO-GIII sample design
If the SAKURA-X board is configured with a sample AES design distributed by AIST [here](https://www.risec.aist.go.jp/project/sasebo/),
your can use the target class [`SakuraX`](../lib/cw_plugins/targets/SakuraX.py) to control the target hardware.

## Target specific options
When connecting to the target hardware with `cw.target` routine,
you need to specify the serial port connected to USB interface of the SAKURA-X as `serial_port` keyword argument.
```python
import chipwhisperer as cw
from cw_plugins.targets import SakuraX
scope = cw.scope() # or Visa oscilloscope
target = cw.target(scope, SakuraX, serial_port="/dev/ttyUSB0") # modify the serial port as needed
```

# [ESP32_AES128](../hardware/ESP32_AES128/)

This is PlatformIO project for ESP32 with AES-128 hardware core.

Please change macro in `main.cpp` as you like.
* CPU_FREQ: CPU frequency in MHz
* LED_PIN: GPIO pin number for LED
* TRIGGER_PIN: GPIO pin number for trigger signal

If encrpition key is set, the LED is turned on.

The trigger signal is asserted when the encryption starts and deasserted when the encryption ends.

To communicate with the ESP32, the UART-USB converter is required.

## Target specific options
When connecting to target hardware with `con` method,
you need to specify the serial port connected to USB interface of the SAKURA-X as `serial_port` keyword argument.
```python
import chipwhisperer as cw
from cw_plugins.targets import ESP32
scope = cw.scope() # or Visa oscilloscope
targrt = cw.target(scope, ESP32, serial_port="/dev/ttyUSB0") # modify the serial port as needed
```

Baud rate is defaulted to 115200, but you can change it by setting `baud` keyword argument.

# SAKURA-X Shell
This is a our template of SAKURA-X board for easy evaluation of your cryptographic module.
For more information, please refer to its [repo](https://github.com/hal-lab-u-tokyo/sakura-x-shell).

This repository provides a driver template.

## Initial board setup
Before using the SAKURA-X Shell, please configure the Spartan-6 FPGA with the provided bitstream or your own bitstream.
Detailed setup instructions are available in the [sakura-x-shell repository](https://github.com/hal-lab-u-tokyo/sakura-x-shell).

### Connection and hardware reset

Connection arguments passed to `cw.target` (internally calling `SakuraXShellBase._con`) are `serial_number=None`, `data_port=None`, `reset_port=None`.
On Linux, discovery searches `/dev/sakura-x-shell/<serial>/` for valid `data`
and `reset` links created by the [udev rules](setup.md#installing-udev-rules-linux-only).
When multiple boards are connected, `serial_number` is necessary to select the intended board. If only one board is connected, it is optional.
On other systems (e.g., Windows, macOS), auto detection and `serial_number` based discovery are not available, so both `data_port` and `reset_port` must be specified explicitly.


```python
# One connected board: automatic selection
target = cw.target(scope, SakuraXShellExampleAES128BitRTL)
# Or select a board (replace the example serial with your board's serial)
target = cw.target(scope, SakuraXShellExampleAES128BitRTL, serial_number="FT7A1234")
# Or provide both ports explicitly, including on Windows/macOS with VCP support
target = cw.target(scope, SakuraXShellExampleAES128BitRTL,
                   data_port="/dev/ttyUSB0", reset_port="/dev/ttyUSB1")
```

On connection, the driver calls `reset_interface()` to pulse Channel B RTS# and clear the serial buffers, then `soft_reset()` to reset the target logic on the Kintex-7. Both methods are available on the connected target.

# CW305 Shell

The [CW305 Shell](../hardware/cw305-shell/) uses an acknowledged USB protocol for FPGA access. The Python driver can program the FPGA at connection time. With a ChipWhisperer scope connected to the 20-pin connector, select the trigger from TIO4. For an external oscilloscope, the CW305 also exposes TIO4 on JP3 pin 33.

```python
scope.adc.basic_mode = "rising_edge"
scope.trigger.triggers = "tio4"
```

# CW310 Shell

The [CW310 Shell](../hardware/cw310-shell/) supports the same access and bitstream selection as CW305. Its VexRiscv example also supports a hardware UART.

## Common shell API

The target object provides the common communication API for all three boards. Use `target.fpga_write(addr, data)` to write a word or a sequence of words. Use `target.fpga_read(addr, count)` to read a NumPy array of 32-bit words. Addresses are byte addresses, and each transfer carries 1 to 16 words.

When the driver loads a hardware handoff file (`.hwh`), `target.memmap` exposes the peripherals visible to the host. For example, a peripheral named `crypto_core` has `target.memmap.crypto_core.base` and `.high` addresses. To parse the file directly, pass the host AXI master instance to `vivado_parse_memmap` from `cw_plugins.targets.utils`. Use `/controller_AXI_0` on SAKURA-X and `/usb_interface_0` on CW305 and CW310.

For a custom capture target, derive from the board's shell base and implement `loadEncryptionKey(key)`, `loadInput(plaintext)`, `go()`, `readOutput()`, and `getExpected()`. Override `isDone()` when completion requires polling.

The AES examples share the IP core driver across boards. The mixins implement the register operations for loading a key and plaintext, starting encryption, and reading the ciphertext. RTL and HLS cores use different register interfaces, implemented in [AES128RTLMixin](../lib/cw_plugins/targets/AES128RTLMixin.py) and [AES128HLSMixin](../lib/cw_plugins/targets/AES128HLSMixin.py), respectively.

Each concrete target inherits from the IP core mixin first and the board-specific shell base second. For example, `CW310ShellExampleAES128BitRTL(AES128RTLMixin, CW310ShellBase)` uses the shared RTL driver and issues its register accesses through the CW310 shell. The same mixin works with `SakuraXShellBase` and `CW305ShellBase`. See the [SAKURA-X](../lib/cw_plugins/targets/SakuraShellAESExamples.py), [CW305](../lib/cw_plugins/targets/CW305ShellAESExamples.py), and [CW310](../lib/cw_plugins/targets/CW310ShellAESExamples.py) target definitions.

<a id="example-implementations-of-cw305-shell"></a>

## AES hardware examples

| Board | RTL target | HLS target | Trigger |
| --- | --- | --- | --- |
| SAKURA-X | `SakuraXShellExampleAES128BitRTL` | `SakuraXShellExampleAES128BitHLS` | CN8 pin 1 |
| CW305 | `CW305ShellExampleAES128BitRTL` | `CW305ShellExampleAES128BitHLS` | TIO4 |
| CW310 | `CW310ShellExampleAES128BitRTL` | `CW310ShellExampleAES128BitHLS` | TIO4 |

Select the core with the `implementation` keyword. RTL supports `aist` (default), `google`, `rsm`, and `ti`. HLS supports `naive` (default) and `rsm`.

```python
import chipwhisperer as cw
from cw_plugins.targets import CW305ShellExampleAES128BitRTL

scope = cw.scope()
target = cw.target(scope, CW305ShellExampleAES128BitRTL, implementation="aist")
```

CW305 and CW310 use the bundled bitstream and HWH for the selected implementation by default. For a custom build, pass matching `bsfile` and `hwh_file` paths. On SAKURA-X, program the Kintex-7 with the matching design before connecting. The RTL and HLS classes use the bundled HWH by default and accept `hwh_file` for a custom design.

# VexRiscv_SCA

[VexRiscv_SCA](../hardware/VexRiscv_SCA/) provides the FPGA designs, SDK and prebuilt bitstreams. The three boards share [VexRiscvMixin](../lib/cw_plugins/targets/VexRiscvMixin.py) for ELF loading and CPU control. Applications exchange bytes with the host through `target.send_bytes(data)` and `target.recv_bytes(length)`. The pseudo serial interface uses an AXI buffer. CW310 also supports UART Lite through SAM3X USB CDC.

When defining a CW310 UART Lite target, place `UartLiteMixin` before `VexRiscvMixin` or any base class that inherits from it. For example, the AES target declares its bases as `CW310VexRiscvUartliteAESExample(UartLiteMixin, VexRiscvAESExample, CW310ShellBase)`. Python then resolves `send_bytes()`, `recv_bytes()`, and `_flush_serial()` to their UART Lite implementations. Reversing the first two bases selects the AXI buffer implementations for those methods. See the [AES target definition](../lib/cw_plugins/targets/VexRiscvAESExamples.py) as an example.

## AES example on VexRiscv_SCA

| Board and transport | Python target class | Supported memory configurations |
| --- | --- | --- |
| SAKURA-X, AXI buffer | `SakuraXVexRiscvAESExample` | split-bram, unified-bram, ddr |
| CW305, AXI buffer | `CW305VexRiscvAESExample` | split-bram, unified-bram |
| CW310, AXI buffer | `CW310VexRiscvAESExample` | split-bram, unified-bram, ddr |
| CW310, UART Lite | `CW310VexRiscvUartliteAESExample` | split-bram, unified-bram, ddr |

The [AES example classes](../lib/cw_plugins/targets/VexRiscvAESExamples.py) try to automatically select the bundled ELF by board, memory configuration, and `masked` (default `False`) based on provided hwh file.
For unified BRAM or DDR, pass the design's HWH explicitly so the driver selects the matching ELF.
If the memory configuration is unknown or the HWH argument is omitted, the example selects split BRAM configuration.
For a custom program, a target built with `VexRiscvMixin` accepts `program` at connection time.
The [AES firmware sources](../lib/cw_plugins/targets/aes_soft/) can be built with the board's SDK.

For example, to run masked AES on a CW310 UART Lite DDR design:

```python
import chipwhisperer as cw
from cw_plugins.targets import CW310VexRiscvUartliteAESExample

scope = cw.scope()
target = cw.target(scope, CW310VexRiscvUartliteAESExample,
                   bsfile="prebuilt_cw310-uartlite.ddr.bit",
                   hwh_file="prebuilt_cw310-uartlite.ddr.hwh",
                   masked=True)
```

The driver detects the CW310 serial port automatically.
If it cannot identify a unique port, pass `serial_port` explicitly. For SAKURA-X, use the same board selection arguments as the hardware AES examples.


## Code snippet for just running AES-128 encryption (without trace acquisition)


```python
import chipwhisperer as cw

... # target instantiation here as described above

# key, plaintext generator in Chipwhisperer
ktp = cw.ktp.Basic()

# key loading
key = ktp.next_key()
print("key:", key)
target.loadEncryptionKey(key)

# plaintext loading
plaintext = ktp.next_text()
print("plaintext:", plaintext)
target.loadInput(plaintext)

# start encryption
target.go()

# wait for enough time or check the status of the target

# read ciphertext
ciphertext = cw.bytearray(target.readOutput())
print("ciphertext:", ciphertext)

expected = cw.bytearray(target.getExpected())
if ciphertext == expected:
	print("Success!")
else:
	print("Failed!")

```
