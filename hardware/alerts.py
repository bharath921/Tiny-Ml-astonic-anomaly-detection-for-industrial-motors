"""LEDs, buzzer and OLED. Any part that is missing is skipped, and monitoring continues."""
import json
import threading
from pathlib import Path

CONFIG = json.loads((Path(__file__).parent / "config.json").read_text(encoding="utf8"))["alerts"]
LED_FOR = {"NORMAL": "green", "WARNING": "yellow", "ANOMALY": "red", "SENSOR ERROR": "yellow"}


class AlertPanel(threading.Thread):
    """update() only stores the newest state. The slow device work happens in this thread."""

    def __init__(self, config=CONFIG):
        super().__init__(daemon=True, name="AlertPanel")
        self.problems, self.leds, self.buzzer, self.oled = [], {}, None, None
        self.wake, self.snapshot, self.sounding, self.silenced = threading.Event(), None, None, None
        try:
            from gpiozero import LED, Buzzer
            self.leds = {color: LED(config[f"{color}_led"]) for color in ("green", "yellow", "red")}
            self.buzzer = Buzzer(config["buzzer"])
        except Exception as error:
            self.problems.append(f"LEDs and buzzer are off: {error}")
        try:
            from luma.core.interface.serial import i2c
            from luma.oled.device import ssd1306
            self.oled = ssd1306(i2c(port=1, address=int(config["oled_address"], 16)))
        except Exception as error:
            self.problems.append(f"The OLED is off: {error}")
        self.start()

    def update(self, snapshot):
        self.snapshot = snapshot
        self.wake.set()

    def silence(self):
        """Quiet the buzzer until the machine state changes."""
        self.silenced = (self.snapshot or {}).get("machine")
        self.wake.set()

    def run(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            try:
                self.show(self.snapshot)
            except Exception as error:
                self.problems = [f"Alert output failed: {error}"]

    def show(self, snapshot):
        if not snapshot:
            return
        state = snapshot["machine"]
        for color, led in self.leds.items():
            led.on() if LED_FOR.get(state) == color else led.off()
        if state != self.silenced:
            self.silenced = None
        wanted = None if self.silenced else state if state in ("WARNING", "ANOMALY") else None
        if self.buzzer and wanted != self.sounding:
            self.buzzer.off()
            if wanted == "ANOMALY":
                self.buzzer.beep(on_time=0.3, off_time=0.7)
            elif wanted == "WARNING":
                self.buzzer.beep(on_time=0.1, off_time=0.1, n=2)
        self.sounding = wanted
        if self.oled:
            from luma.core.render import canvas
            value = lambda name, digits: ("--" if snapshot["sensors"][name]["value"] is None
                                          else f"{snapshot['sensors'][name]['value']:.{digits}f}")
            with canvas(self.oled) as draw:
                draw.text((0, 0), state, fill="white")
                draw.text((0, 16), f"Temp {value('temperature', 1)} C", fill="white")
                draw.text((0, 28), f"{value('voltage', 2)} V  {value('current', 2)} A", fill="white")
                draw.text((0, 40), f"Vib {value('vibration', 2)} g", fill="white")
                draw.text((0, 52), ", ".join(snapshot["causes"])[:21], fill="white")
