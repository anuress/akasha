"""The process an agent runs as its MCP server: it forwards stdio to the shared daemon,
starts that daemon when there is none, and carries the session over when it dies.

There is one of these per session, so it imports only the standard library, and little of
it. It is a single thread on raw descriptors: a second thread blocked on stdin aborts the
interpreter at exit.
"""
from __future__ import annotations

import hashlib
import json
import os
import select
import socket
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

START_LOCK = "start.lock"
# sockaddr_un holds 104 bytes on macOS and 108 on Linux, the terminating NUL included.
MAX_SOCKET_PATH = 103
REPLAY_ID = "akasha-replay"

# What may be sent again when the daemon dies with the answer outstanding. A repeated read
# can log its event twice, which is harmless.
READ_TOOLS = frozenset({
    "knowledge_search", "knowledge_get", "knowledge_fsck", "knowledge_timeline",
    "knowledge_related", "feature_show", "doctor", "knowledge_feed_get",
    "knowledge_feed_query"})
WRITE_TOOLS = frozenset({
    "knowledge_write", "knowledge_update", "knowledge_append", "knowledge_archive",
    "knowledge_feed"})

UNCERTAIN = ("akasha restarted during this call; it may or may not have been applied. "
             "Search before retrying.")


def _fingerprint(package: Path, installed: Path) -> str:
    """Names the code a daemon runs, so that an upgrade gets a daemon of its own. The
    directory's own mtime would not do: the first import adds a __pycache__ to it."""
    parts = [sys.prefix]
    for source in sorted(package.glob("*.py")):
        stat = source.stat()
        parts.append(f"{source.name} {stat.st_mtime_ns} {stat.st_size}")
    parts += sorted(n for n in os.listdir(installed) if n.endswith(".dist-info"))
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


def socket_path(home: Path | None = None) -> Path:
    """Where the daemon for the code on disk listens."""
    build = _fingerprint(Path(__file__).parent, Path(sysconfig.get_path("purelib")))
    return (home or Path.home()) / ".akasha" / "run" / f"{build}.sock"


def unsupported(path: Path) -> str | None:
    """Why this machine cannot use a daemon at all, or None when it can."""
    if sys.platform == "win32" or not hasattr(socket, "AF_UNIX"):
        return "the shared server needs Unix sockets"
    if len(os.fsencode(path)) > MAX_SOCKET_PATH:
        return f"{path} is too long for a Unix socket"
    return None


def listening(path: Path) -> bool:
    """Whether a daemon answers there. Its files prove nothing: a killed one leaves them."""
    with socket.socket(socket.AF_UNIX) as probe:
        try:
            probe.connect(str(path))
        except (FileNotFoundError, ConnectionError):
            return False
    return True


def _command(path: Path) -> list[str]:
    # -P: the daemon's working directory must not be able to shadow a module.
    return [sys.executable, "-P", "-m", "akasha.daemon", str(path)]


def _dial(path: Path, cwd: str) -> socket.socket | None:
    link = socket.socket(socket.AF_UNIX)
    try:
        link.connect(str(path))
        # The first line is ours, not MCP. An upgraded akasha can be at the other end of a
        # proxy that is still running the old code, so its shape has to stay readable.
        link.sendall(json.dumps({"cwd": cwd}).encode() + b"\n")
    except (FileNotFoundError, ConnectionError):
        link.close()
        return None
    except BaseException:
        link.close()
        raise
    return link


def _start(path: Path, cwd: str, timeout: float) -> socket.socket:
    log_path = path.with_suffix(".log")
    with log_path.open("wb") as log:
        # A session of its own, so a signal meant for the agent does not reach the daemon.
        child = subprocess.Popen(_command(path), cwd=path.parent.parent, stdout=log,
                                 stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        link = _dial(path, cwd)
        if link is not None:
            return link
        if child.poll() is not None:
            said = log_path.read_text(errors="replace").strip().splitlines()
            raise OSError(said[-1] if said else f"the daemon exited with {child.returncode}")
        time.sleep(0.02)
    # Left alone it could come up later, as a second daemon that nobody uses.
    child.kill()
    child.wait()
    raise OSError(f"the daemon did not answer within {timeout:g} seconds")


def _connect(cwd: str, timeout: float) -> socket.socket:
    """A connection to the current build's daemon, started if need be. OSError says why not."""
    path = socket_path()
    reason = unsupported(path)
    if reason:
        raise OSError(reason)
    import fcntl

    run_dir = path.parent
    run_dir.parent.mkdir(mode=0o700, exist_ok=True)
    run_dir.mkdir(exist_ok=True)
    # Whoever reaches the socket can write to the knowledge base.
    run_dir.chmod(0o700)
    link = _dial(path, cwd)
    if link is not None:
        return link
    with (run_dir / START_LOCK).open("a+") as lock:
        # Held until the daemon answers: a second proxy waits here instead of starting
        # another, and an idle daemon does not exit while someone is looking for it.
        fcntl.flock(lock, fcntl.LOCK_EX)
        link = _dial(path, cwd)
        if link is not None:
            return link
        path.unlink(missing_ok=True)
        return _start(path, cwd, timeout)


def _parse(line: bytes) -> dict:
    """The message, or {} for anything the daemon should judge rather than us."""
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return {}
    return message if isinstance(message, dict) else {}


def _request_id(message: dict):
    found = message.get("id")
    return found if isinstance(found, (str, int)) else None


def _params(message: dict) -> dict:
    params = message.get("params")
    return params if isinstance(params, dict) else {}


class _Session:
    def __init__(self, cwd: str, timeout: float):
        # Read once: the directory can be deleted while the agent still runs.
        self.cwd = cwd
        self.link: socket.socket | None = _connect(cwd, timeout)
        self.timeout = timeout
        self.partial = b""                      # of a reply whose end has not arrived
        # For the client, written as it takes it: waiting on a client that is itself busy
        # sending would leave both waiting for the other to read.
        self.out = bytearray()
        self.pending: dict[str | int, bytes] = {}
        self.resent: set[str | int] = set()
        self.initialize: bytes | None = None
        self.initialized: bytes | None = None
        self.greeted = False                    # the client has its initialize reply

    def from_client(self, line: bytes) -> None:
        message = _parse(line)
        method, request = message.get("method"), _request_id(message)
        if method == "notifications/initialized":
            self.initialized = line
        elif method == "notifications/cancelled":
            cancelled = _params(message).get("requestId")
            if isinstance(cancelled, (str, int)):
                self.pending.pop(cancelled, None)
        if method and request is not None:
            if method == "initialize":
                self.initialize, self.initialized, self.greeted = line, None, False
            # Connect first, so that a write sent after the daemon died is a fresh one
            # and not one whose fate is in doubt.
            if self.link is None and not self._restore():
                self._fail(request, line, self.unreachable)
                return
            self.pending[request] = line
        if self.link is not None:
            self._send(line)

    def from_daemon(self) -> None:
        try:
            data = self.link.recv(65536)
        except OSError:
            data = b""
        if not data:
            self._lost()
            return
        # Whole lines only: the start of a reply that never ends would swallow the next one.
        whole, newline, self.partial = (self.partial + data).rpartition(b"\n")
        if not newline:
            return
        for line in whole.split(b"\n"):
            message = _parse(line)
            if "method" in message:
                continue
            answered = self.pending.pop(_request_id(message), None)
            if answered is not None and answered == self.initialize:
                self.greeted = True
            self.resent.discard(_request_id(message))
        self.out += whole + newline

    def _send(self, line: bytes) -> None:
        try:
            self.link.sendall(line)
        except OSError:
            self._lost()

    def _lost(self) -> None:
        """The daemon is gone. Settle what it left unanswered; with nothing unanswered, the
        next request reconnects, so a crash does not make every idle session start one."""
        self.link.close()
        self.link, self.partial = None, b""
        unanswered, self.pending = self.pending, {}
        again = {}
        for request, line in unanswered.items():
            message = _parse(line)
            repeatable = (message.get("method") != "tools/call"
                          or _params(message).get("name") in READ_TOOLS)
            if not repeatable:
                self._fail(request, line, UNCERTAIN)
            elif request in self.resent:
                self.resent.discard(request)
                self._fail(request, line, "akasha stopped twice on this request; "
                                          "run akasha doctor")
            else:
                again[request] = line
        if not again:
            return
        if not self._restore():
            for request, line in again.items():
                self._fail(request, line, self.unreachable)
            return
        self.pending.update(again)
        self.resent.update(again)
        for line in again.values():
            if self.link is None:
                return                          # lost again, and settled by that
            self._send(line)

    def _restore(self) -> bool:
        """A new connection in the state the client believes the old one is in."""
        try:
            link = _connect(self.cwd, self.timeout)
            if self.initialize is not None and self.greeted:
                # The client has its answer; this one is ours to swallow.
                replay = {**json.loads(self.initialize), "id": REPLAY_ID}
                link.settimeout(self.timeout)
                link.sendall(json.dumps(replay).encode() + b"\n")
                reply = b""
                while not reply.endswith(b"\n"):
                    data = link.recv(65536)
                    if not data:
                        raise ConnectionError("the daemon hung up")
                    reply += data
                link.settimeout(None)
                if self.initialized is not None:
                    link.sendall(self.initialized)
        except OSError as exc:
            self.unreachable = f"akasha is unavailable ({exc}); run akasha doctor"
            return False
        self.link = link
        return True

    def _fail(self, request: str | int, line: bytes, text: str) -> None:
        reply = {"jsonrpc": "2.0", "id": request}
        if _parse(line).get("method") == "tools/call":
            reply["result"] = {"isError": True, "content": [{"type": "text", "text": text}]}
        else:
            reply["error"] = {"code": -32000, "message": text}
        self.out += json.dumps(reply).encode() + b"\n"


def run(connect_timeout: float = 10) -> str | None:
    """Forward until the client closes stdin, then None. A string is the reason no daemon
    can be used; nothing has been read from stdin then, so the caller can still serve."""
    try:
        session = _Session(os.getcwd(), connect_timeout)
    except OSError as exc:
        return str(exc)
    partial = b""
    try:
        while True:
            watched = [0] if session.link is None else [0, session.link]
            ready, writable, _ = select.select(watched, [1] if session.out else [], [])
            if writable:
                # No more than a pipe reported as ready is sure to take without blocking.
                del session.out[:os.write(1, session.out[:select.PIPE_BUF])]
            # The daemon first: if it died, a request read now must find that out before it
            # is sent, not after.
            if session.link in ready:
                session.from_daemon()
            if 0 in ready:
                data = os.read(0, 65536)
                if not data:
                    # What the client still takes; it may be waiting for this exit instead.
                    while session.out and select.select([], [1], [], 1)[1]:
                        del session.out[:os.write(1, session.out[:select.PIPE_BUF])]
                    return None         # a write still running completes in the daemon
                *lines, partial = (partial + data).split(b"\n")
                for line in lines:
                    session.from_client(line + b"\n")
    except BrokenPipeError:
        return None                     # the client is gone; every send to the daemon is caught
