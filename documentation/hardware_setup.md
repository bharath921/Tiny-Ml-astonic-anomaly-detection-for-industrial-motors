# Connect the hardware

Do this once you have the parts. Until then, "Simulated motor" in the dashboard runs the same software.

**Nothing here has been tested on real hardware yet.** Check the markings on your own modules, because boards with the same name can differ.

## Safety

- Use only the 12 V DC motor. Never connect mains or 415 V to these parts.
- Switch off the 12 V supply and the Raspberry Pi before you change a wire.
- Put a fuse in the 12 V line, rated just above the motor's normal current.
- Check the motor's **stall current**. It must stay below 3.2 A, the limit of an INA219 board with a 0.1 ohm resistor.
- Cover the fan blades or shaft, and fix the motor firmly.
- Raspberry Pi pins accept 3.3 V at most. Never connect 5 V or 12 V to them.

## Wiring

"Pin" is the physical pin number on the 40-pin header.

| Part | Its pin | Raspberry Pi | Pin |
| --- | --- | --- | ---: |
| **INMP441 microphone** | VDD | 3.3 V | 1 |
| | GND and L/R | Ground | 39 |
| | SCK | GPIO18 | 12 |
| | WS | GPIO19 | 35 |
| | SD | GPIO20 | 38 |
| **ADXL345 accelerometer** | VCC and CS | 3.3 V | 17 |
| | GND and SDO | Ground | 9 |
| | SDA | GPIO2 | 3 |
| | SCL | GPIO3 | 5 |
| **INA219 current sensor** | VCC | 3.3 V | 17 |
| | GND | Ground | 9 |
| | SDA, SCL | GPIO2, GPIO3 (shared) | 3, 5 |
| **OLED (SSD1306, I2C)** | VCC | 3.3 V | 17 |
| | GND | Ground | 9 |
| | SDA, SCL | GPIO2, GPIO3 (shared) | 3, 5 |
| **DS18B20 thermometer** | VDD | 3.3 V | 17 |
| | GND | Ground | 25 |
| | DATA | GPIO4 | 7 |
| **Green, yellow, red LED** | long leg, each through 330 ohm | GPIO17, GPIO27, GPIO22 | 11, 13, 15 |
| | short leg | Ground | 14 |
| **Active buzzer** | signal, see below | GPIO23 | 16 |

- **DS18B20:** add a 4.7 kilohm resistor between DATA and 3.3 V. Ready-made modules often include it.
- **Buzzer:** drive it through a transistor (for example 2N2222 with a 1 kilohm base resistor), or use a 3-pin buzzer module that accepts 3.3 V. Do not power it from the GPIO pin.
- **Keep GPIO16 (pin 36) free.** The microphone driver uses it.

### Motor circuit

```
12 V supply (+) -- fuse -- switch -- INA219 VIN+
                                     INA219 VIN-  -- motor (+)
                                                     motor (-) -- 12 V supply (-)
12 V supply (-) ------------------------------------ Raspberry Pi ground (pin 20)
```

- Put a flyback diode (1N5819 or 1N4007) across a brushed motor, with the striped end on motor (+).
- The two grounds must be joined, or the INA219 readings are meaningless.
- Power the Raspberry Pi from its own 5 V supply, not from the motor supply.

### Mounting

- **ADXL345:** screw or glue it hard onto the motor body or its bracket. A loose sensor measures itself rattling.
- **DS18B20:** tape or clip it onto the motor body.
- **INMP441:** 5 to 10 cm from the motor, out of the fan's air flow.
- Keep every sensor in the same place after calibration.

## Install

Use the **64-bit** Raspberry Pi OS. The INT8 runtime has no 32-bit version, and without it the KAIST replay falls back to float32.

1. Copy the project folder to the Raspberry Pi and open a terminal in it.
2. `bash deploy/install_pi.sh`. It installs the packages and turns on I2C, one-wire and the microphone. It keeps a copy of your old `config.txt`.
3. `sudo reboot`
4. `.venv/bin/python hardware/check_sensors.py`. Each sensor must say OK.
5. `.venv/bin/python dashboard/app.py --set-password`
6. `.venv/bin/python dashboard/app.py --mode hardware --host 0.0.0.0`
7. On a phone or laptop on the same Wi-Fi, open `http://<Pi address>:5000`. `hostname -I` shows the address. Sign in with your password. Use only a network you trust, because the connection is not encrypted.
8. Once it all works, start it at every power-on: `sudo systemctl enable --now machine-monitor`. It restarts by itself if monitoring freezes for 30 seconds.

## First calibration

1. Run the motor normally for 10 minutes so that it is warm.
2. Choose 10 min and press **Calibrate healthy baseline**. Do not touch the motor or talk near the microphone.
3. The status changes from "Needs baseline" to "Normal".

Calibrate again after you move a sensor or change the motor, its speed or its load.

## Train the neural network on your motor

The healthy baseline works at once. To use an INT8 autoencoder for sound and vibration:

1. Copy `data/prototype/healthy_baseline.npz` from the Pi to the same folder on your PC.
2. On the PC: `python training/train_prototype.py`
3. Copy the new folder `data/prototype/models` back to the Pi and restart the dashboard.

It needs at least 5 minutes of healthy data. A new calibration makes the old model expire, and the app says so.

## Test it and score the results

Record labelled tests in the dashboard, then run `.venv/bin/python evaluation/evaluate_prototype.py`. The steps are in the [dashboard notes](../dashboard/README.md#record-a-test). Keep a guard over moving parts, and switch the motor off before you attach or remove anything.

## Measure real performance

`.venv/bin/python quantization/benchmark.py` measures each model on the Pi and saves `results/benchmark.csv`. Only these numbers count as on-device results in your report.

## If something fails

| Message | Likely cause |
| --- | --- |
| `Remote I/O error` | SDA or SCL is loose, or the address differs. `i2cdetect -y 1` should show 53 (ADXL345), 40 (INA219) and 3c (OLED) |
| `Expected an ADXL345` | A different accelerometer. Tell me its markings |
| `The microphone sends only zeros` | SD, SCK or WS is swapped or loose |
| `No such device` from the microphone | Restart after installing. `arecord -l` should list `sndrpigooglevoi` |
| `No DS18B20 found` | The resistor is missing, or DATA is not on GPIO4 |
| Voltage reads 0 | The 12 V supply is off, or the grounds are not joined |

Pins, addresses and rates are in `hardware/config.json`. Limits are in `dashboard/config.json`. Set the temperature limits from your motor's datasheet.
