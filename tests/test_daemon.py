"""The shared server, driven over its real socket in a process of its own.

A Unix socket path holds about a hundred bytes and pytest's temporary directories are
longer than that, so these tests keep their HOME directly under /tmp.
"""
import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

TOOL_COUNT = 14
RUN = "import asyncio, sys; from akasha import daemon; " \
      "asyncio.run(daemon.run(sys.argv[1], idle_seconds=float(sys.argv[2])))"
IN_PROCESS = "from akasha.mcp_server import serve; serve()"
INITIALIZE = {"protocolVersion": "2025-06-18", "capabilities": {},
              "clientInfo": {"name": "test", "version": "1"}}


def _until(condition, seconds=10.0):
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


class Daemon:
    def __init__(self, home: Path, idle_seconds: float):
        self.home = home
        self.run_dir = home / ".akasha" / "run"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.socket_path = self.run_dir / "test.sock"
        self.sockets: list[socket.socket] = []
        self.process = subprocess.Popen(
            [sys.executable, "-c", RUN, str(self.socket_path), str(idle_seconds)],
            env={**os.environ, "HOME": str(home)}, cwd=home)
        _until(lambda: self.pid_file.exists() or self.process.poll() is not None)
        assert self.pid_file.exists(), "the daemon never listened"

    @property
    def pid_file(self) -> Path:
        return self.socket_path.with_suffix(".pid")

    def connect(self) -> socket.socket:
        link = socket.socket(socket.AF_UNIX)
        link.settimeout(15)
        link.connect(str(self.socket_path))
        self.sockets.append(link)
        return link

    def client(self, cwd: Path | None = None) -> Client:
        link = self.connect()
        link.sendall(json.dumps({"cwd": str(cwd or self.home)}).encode() + b"\n")
        stream = link.makefile("rwb")
        client = Client(stream, stream)
        client.hang_up = lambda: (link.shutdown(socket.SHUT_RDWR), stream.close(), link.close())
        return client

    def alive(self) -> bool:
        return self.process.poll() is None


@pytest.fixture
def home():
    path = Path(tempfile.mkdtemp(prefix="ak-", dir="/tmp"))
    yield path
    shutil.rmtree(path)


@pytest.fixture
def daemon(home):
    started = []

    def start(idle_seconds: float = 600) -> Daemon:
        started.append(Daemon(home, idle_seconds))
        return started[-1]

    yield start
    for each in started:
        for link in each.sockets:
            link.close()
        each.process.kill()
        each.process.wait()


def _checkout(path: Path) -> Path:
    path.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    return path


def _held(path: Path):
    """An exclusive lock on `path`, held until the returned file is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def test_sessions_open_at_once_each_keep_their_own_checkout(daemon, home):
    """One process serves both, so only the session can say which repo a write belongs to."""
    server = daemon()
    first = server.client(_checkout(home / "sample-repo"))
    second = server.client(_checkout(home / "other-repo"))

    assert [len(c.call("tools/list", {})["result"]["tools"]) for c in (first, second)] \
        == [TOOL_COUNT, TOOL_COUNT]
    assert first.tool("knowledge_write", title="One", body="text")["repo"] == "sample-repo"
    assert second.tool("knowledge_write", title="Two", body="text")["repo"] == "other-repo"


def test_a_new_session_sees_a_directory_that_became_another_checkout(daemon, home):
    """The repo of a directory is cached for speed, and a process per session used to bound
    how long a stale answer could live. The shared one has to do it on connect."""
    outer = _checkout(home / "sample-repo")
    inner = outer / "nested"
    inner.mkdir()
    server = daemon()
    before = server.client(inner).tool("knowledge_write", title="One", body="text")
    subprocess.run(["git", "init", "-q"], cwd=inner, check=True)

    after = server.client(inner).tool("knowledge_write", title="Two", body="text")

    assert (before["repo"], after["repo"]) == ("sample-repo", "nested")


def test_a_request_longer_than_the_stream_default_is_read_whole(daemon):
    """asyncio refuses a line over 64 KB unless told otherwise, and documents are longer."""
    client = daemon().client()
    body = "x" * 300_000

    doc = client.tool("knowledge_write", title="Long", body=body, repo="r")

    read = client.tool("knowledge_get", id=doc["id"], max_chars=10, offset=0)
    assert read["withheld_chars"] > 299_000


def test_a_line_that_is_not_json_does_not_end_the_session(daemon):
    client = daemon().client()
    client.writer.write(b"not json\n")

    assert "result" in client.call("tools/list", {})


def test_a_write_outlives_its_client_and_keeps_the_daemon_up_until_it_lands(daemon, home):
    """An agent that quits mid-write must not lose it, neither to its own hang-up nor to
    the idle exit that hang-up starts counting towards."""
    server = daemon(idle_seconds=0.3)
    other = server.client()
    (home / "prices.csv").write_text("item,note\nbolt,Brass fastener\n")
    blocked = _held(home / ".akasha" / "files" / ".locks" / "prices.lock")
    leaver = server.client()
    leaver.start("tools/call", {"name": "knowledge_feed", "arguments": {
        "path": "prices.csv", "name": "prices", "settings": {"key": "item"},
        "repo": "sample-repo"}})
    time.sleep(0.3)                     # until the call is waiting on the lock
    leaver.hang_up()

    assert "result" in other.call("tools/list", {}), "one client leaving disturbed another"
    other.hang_up()
    time.sleep(1)
    assert server.alive(), "exited as idle with a write still running"

    blocked.close()
    dataset = home / ".akasha" / "knowledge" / "sample-repo" / "datasets" / "prices.md"
    assert _until(dataset.exists)
    assert _until(lambda: not server.alive()), "nothing was left to wait for"


def test_a_connection_that_says_nothing_is_only_a_probe(daemon):
    """`doctor` learns whether the daemon runs by connecting and closing."""
    server = daemon()
    server.connect().close()

    assert "result" in server.client().call("tools/list", {})


def test_an_idle_daemon_exits_and_leaves_no_files(daemon):
    server = daemon(idle_seconds=0.3)
    server.socket_path.with_suffix(".log").write_text("")
    server.client().hang_up()

    assert _until(lambda: not server.alive())
    assert server.process.returncode == 0
    assert [p.name for p in server.run_dir.iterdir()] == ["start.lock"]


def test_a_quiet_client_keeps_the_daemon_running(daemon):
    """An agent can think for longer than the idle limit between two calls."""
    server = daemon(idle_seconds=0.3)
    client = server.client()
    time.sleep(1)

    assert "result" in client.call("tools/list", {})


def test_the_daemon_stays_while_a_proxy_holds_the_start_lock(daemon):
    """The holder is about to connect, so exiting now would leave it with no server."""
    server = daemon(idle_seconds=0.3)
    starting = _held(server.run_dir / "start.lock")
    time.sleep(1)
    assert server.alive() and server.socket_path.exists()

    starting.close()
    assert _until(lambda: not server.alive())


def test_an_mcp_library_without_the_private_api_is_refused_before_listening(home):
    """The per-connection loop is not public API. Listening without it would accept sessions
    that can only fail, when the caller could still have served them another way."""
    path = home / "test.sock"
    patched = ("from akasha import daemon, mcp_server; "
               "mcp_server.build_server = lambda: object(); daemon.main()")

    result = subprocess.run([sys.executable, "-c", patched, str(path)], text=True,
                            env={**os.environ, "HOME": str(home)}, capture_output=True,
                            timeout=20)

    assert result.returncode == 1
    assert "mcp library" in result.stderr.splitlines()[-1]
    assert not path.exists()


def test_the_daemon_answers_exactly_as_a_server_of_ones_own(daemon, home):
    """Sharing a process is meant to be invisible to the agent."""
    shared = daemon().client()
    doc = shared.tool("knowledge_write", title="One", body="## Notes\ntext", repo="r")
    process = subprocess.Popen([sys.executable, "-c", IN_PROCESS], cwd=home,
                               env={**os.environ, "HOME": str(home)},
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        own = Client(process.stdout, process.stdin)
        for method, params in (
                ("tools/list", {}),
                ("tools/call", {"name": "knowledge_get", "arguments": {"id": doc["id"]}}),
                ("tools/call", {"name": "knowledge_get", "arguments": {"id": "k_unknown"}}),
                ("tools/call", {"name": "knowledge_get", "arguments": {"wrong": 1}})):
            assert shared.call(method, params)["result"] == own.call(method, params)["result"]
    finally:
        process.kill()
        process.communicate()
