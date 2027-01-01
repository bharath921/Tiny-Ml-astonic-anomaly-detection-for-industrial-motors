"""Tell systemd that monitoring is alive. Does nothing when systemd did not start the app.

If no message arrives for 30 seconds, systemd restarts the service (see deploy/).
"""
import os
import socket


def notify(message):
    address = os.environ.get("NOTIFY_SOCKET")
    if not address:
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as link:
        link.connect("\0" + address[1:] if address.startswith("@") else address)
        link.sendall(message.encode())
    return True
