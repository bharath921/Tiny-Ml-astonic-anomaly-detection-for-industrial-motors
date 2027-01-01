#!/bin/bash
# Prepare a Raspberry Pi (64-bit Raspberry Pi OS). Run from the project folder:
#   bash deploy/install_pi.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT="$(pwd)"

if [ "$(uname -m)" != "aarch64" ] || [ "$(getconf LONG_BIT)" != "64" ]; then
    echo "Note: this is not 64-bit Raspberry Pi OS. INT8 models need the 64-bit version."
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-gpiozero python3-lgpio alsa-utils i2c-tools
# The GPIO libraries come from Raspberry Pi OS, so the environment must see system packages.
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-pi.txt

CONFIG=/boot/firmware/config.txt
[ -f "$CONFIG" ] || CONFIG=/boot/config.txt
[ -f "$CONFIG.before-machine-monitor" ] || sudo cp "$CONFIG" "$CONFIG.before-machine-monitor"
if ! grep -q "machine monitor settings" "$CONFIG"; then
    sudo tee -a "$CONFIG" > /dev/null <<'SETTINGS'

# machine monitor settings: I2C at 400 kHz, DS18B20 on GPIO4, INMP441 microphone
[all]
dtparam=i2c_arm=on,i2c_arm_baudrate=400000
dtoverlay=w1-gpio
dtoverlay=googlevoicehat-soundcard
SETTINGS
fi
echo "i2c-dev" | sudo tee /etc/modules-load.d/machine-monitor.conf > /dev/null
sudo usermod -aG i2c,gpio,audio "$USER"

sed -e "s|@PROJECT@|$PROJECT|g" -e "s|@USER@|$USER|g" deploy/machine-monitor.service |
    sudo tee /etc/systemd/system/machine-monitor.service > /dev/null
sudo systemctl daemon-reload

echo
echo "Done. Next:"
echo "  1. Restart:          sudo reboot"
echo "  2. Test the sensors: .venv/bin/python hardware/check_sensors.py"
echo "  3. Set a password:   .venv/bin/python dashboard/app.py --set-password"
echo "  4. Start the app:    .venv/bin/python dashboard/app.py --mode hardware --host 0.0.0.0"
echo "  5. Start at power-on, once it all works: sudo systemctl enable --now machine-monitor"
