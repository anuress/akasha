"""Talking to akasha's server processes the way an MCP client does."""
import fcntl
import json
import shutil
import tempfile
import time
from pathlib import Path

import pytest

INITIALIZE = {"protocolVersion": "2025-06-18", "capabilities": {},
              "clientInfo": {"name": "test", "version": "1"}}


def until(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return bool(condition())


class Client:
    """An MCP client over any pair of binary streams."""

    def __init__(self, reader, writer):
        self.reader, self.writer, self.last_id = reader, writer, 0
        self.call("initialize", INITIALIZE)
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, message):
        self.writer.write(json.dumps(message).encode() + b"\n")
        self.writer.flush()

    def start(self, method, params):
        self.last_id += 1
        self.send({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})

    def call(self, method, params):
        self.start(method, params)
        while True:
            line = self.reader.readline()
            assert line, f"the server hung up on {method}"
            message = json.loads(line)
            if message.get("id") == self.last_id:
                return message

    def tool(self, name, **arguments):
        reply = self.call("tools/call", {"name": name, "arguments": arguments})
        return json.loads(reply["result"]["content"][0]["text"])


@pytest.fixture
def home():
    """A HOME directly under /tmp: a Unix socket path holds about a hundred bytes, and
    pytest's temporary directories are longer than that."""
    path = Path(tempfile.mkdtemp(prefix="ak-", dir="/tmp"))
    yield path
    shutil.rmtree(path)


def held(path: Path):
    """An exclusive lock on `path`, held until the returned file is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle
