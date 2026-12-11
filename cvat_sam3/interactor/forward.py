"""Forward a CVAT nuclio event to the host SAM 3 server (scripts/sam3_click_server.py) over its Unix socket."""
import http.client
import json
import socket

SOCK = "/sock/sam3.sock"


class UnixConnection(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("localhost", timeout=300)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(300)
        self.sock.connect(SOCK)


def post(path, body):
    conn = UnixConnection()
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    return r.status, json.loads(r.read())
