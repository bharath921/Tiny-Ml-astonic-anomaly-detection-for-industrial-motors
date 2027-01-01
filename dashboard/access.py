"""One shared password for the dashboard.

Only a salted hash is stored, in data/access.json. Traffic is plain HTTP, so the password
protects against people on the same network opening the page, not against someone who can
record network traffic.
"""
from pathlib import Path
import json
import os
import secrets
import time

from werkzeug.security import check_password_hash, generate_password_hash

MINIMUM_LENGTH, TRIES, WAIT_SECONDS = 8, 5, 60


class Access:
    def __init__(self, folder):
        self.path = Path(folder) / "access.json"
        self.data = json.loads(self.path.read_text(encoding="utf8")) if self.path.exists() else None
        self.failures = {}

    @property
    def enabled(self):
        return self.data is not None

    def set_password(self, password):
        if len(password) < MINIMUM_LENGTH:
            raise ValueError(f"Use at least {MINIMUM_LENGTH} characters.")
        # A new secret also signs out everyone who used the old password.
        self.data = {"password": generate_password_hash(password), "secret": secrets.token_hex(32)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf8") as file:
            json.dump(self.data, file)

    def wait(self, address):
        """Seconds this address must wait after too many wrong passwords."""
        count, last = self.failures.get(address, (0, 0))
        return max(0, round(last + WAIT_SECONDS - time.monotonic())) if count >= TRIES else 0

    def check(self, address, password):
        if self.wait(address):
            return False
        if check_password_hash(self.data["password"], password):
            self.failures.pop(address, None)
            return True
        count, last = self.failures.get(address, (0, 0))
        if time.monotonic() - last > WAIT_SECONDS:
            count = 0
        if len(self.failures) > 1000:
            self.failures.clear()
        self.failures[address] = (count + 1, time.monotonic())
        return False
