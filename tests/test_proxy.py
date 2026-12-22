"""What an agent actually talks to: it must find or start the daemon, and must not let the
daemon's death end the session or apply a write twice."""
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading

import pytest
from serving import Client, home, until  # noqa: F401 - home is a fixture

from akasha import proxy

# sys.exit prints a reason and exits 1, and exits 0 for None.
RUN = "import sys; from akasha import proxy; sys.exit(proxy.run())"
# The same with a scripted daemon, for deaths that have to happen at one exact point.
RUN_SCRIPTED = """
import sys
from akasha import proxy
proxy._command = lambda path: [sys.executable, sys.argv[1], str(path), sys.argv[2]]
sys.exit(proxy.run(connect_timeout=float(sys.argv[3])))
"""
SCRIPTED = '''
import json, os, socket, sys, time
from pathlib import Path

path, mode = Path(sys.argv[1]), sys.argv[2]
spawns = path.with_name("spawns")
with spawns.open("a") as f:
    f.write(f"{os.getpid()}\\n")
life = len(spawns.read_text().split())
if mode == "refuses":
    sys.exit("no such luck")
if mode == "never listens":
    time.sleep(60)
server = socket.socket(socket.AF_UNIX)
server.bind(str(path))
server.listen(16)

def serve(link):
    stream = link.makefile("rwb")
    stream.readline()
    if mode == "hangs up first" and life == 1:
        os._exit(0)
    for line in stream:
        message = json.loads(line)
        with path.with_name("received").open("a") as f:
            f.write(f"{life} {message.get('id')} {message['method']}\\n")
        if "id" not in message:
            continue
        if mode == "dies on initialize" and life == 1:
            os._exit(1)
        if mode == "dies on a call" and message["method"] == "tools/call":
            os._exit(1)
        text = json.dumps(f"life {life}")
        reply = json.dumps({"jsonrpc": "2.0", "id": message["id"],
                            "result": {"content": [{"type": "text", "text": text}]}}).encode()
        if mode == "dies mid-reply" and message["method"] == "tools/call" and life == 1:
            stream.write(reply[:20])
            stream.flush()
            os._exit(1)
        stream.write(reply + b"\\n")
        stream.flush()

import threading
while True:
    link, _ = server.accept()
    threading.Thread(target=serve, args=(link,), daemon=True).start()
'''


class Proxies:
    def __init__(self, home):
        self.home, self.processes = home, []
        self.run_dir = home / ".akasha" / "run"

    def start(self, *command, cwd=None) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, "-c", *(command or (RUN,))], cwd=cwd or self.home,
            env={**os.environ, "HOME": str(self.home)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.processes.append(process)
        return process

    def scripted(self, mode, connect_timeout=10) -> subprocess.Popen:
        script = self.home / "scripted.py"
        script.write_text(SCRIPTED)
        return self.start(RUN_SCRIPTED, str(script), mode, str(connect_timeout))

    def client(self, process=None) -> Client:
        process = process or self.start()
        return Client(process.stdout, process.stdin)

    def spawned(self) -> list[int]:
        return [int(pid) for pid in (self.run_dir / "spawns").read_text().split()]

    def received(self) -> list[str]:
        return (self.run_dir / "received").read_text().splitlines()

    def daemon_pid(self) -> int:
        [pid_file] = self.run_dir.glob("*.pid")
        return int(pid_file.read_text())

    def kill_with_pending(self, client, *requests) -> None:
        """Kill the daemon while it certainly has these unanswered: it is stopped first."""
        pid = self.daemon_pid()
        os.kill(pid, signal.SIGSTOP)
        for request in requests:
            request(client)
        # The proxy forwards in order, so a reply is impossible and the bytes are on the way;
        # give them time to leave the proxy.
        until(lambda: False, 0.3)
        os.kill(pid, signal.SIGKILL)


@pytest.fixture
def proxies(home):
    group = Proxies(home)
    yield group
    for process in group.processes:
        process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
    pids = [int(f.read_text()) for f in group.run_dir.glob("*.pid")]
    if (group.run_dir / "spawns").exists():
        pids += group.spawned()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _tool(name, **arguments):
    return lambda client: client.start("tools/call", {"name": name, "arguments": arguments})


def _reply(client, request_id):
    """The reply to `request_id`, and every other message that came before it."""
    before = []
    while True:
        message = json.loads(client.reader.readline())
        if message.get("id") == request_id:
            return message, before
        before.append(message)


def _alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# --- finding or starting the daemon ----------------------------------------------------

def test_sessions_that_start_together_share_one_daemon(proxies):
    """An orchestrator opens several agents at once; each starting its own is the cost this
    exists to remove."""
    processes = [proxies.scripted("serves") for _ in range(5)]

    assert [proxies.client(p).tool("knowledge_related") for p in processes] == ["life 1"] * 5
    assert len(proxies.spawned()) == 1


def test_a_socket_left_by_a_killed_daemon_is_replaced(proxies, home, monkeypatch):
    monkeypatch.setenv("HOME", str(home))
    path = proxy.socket_path()
    path.parent.mkdir(parents=True)
    left = socket.socket(socket.AF_UNIX)
    left.bind(str(path))
    left.close()

    assert "result" in proxies.client().call("tools/list", {})


def test_a_new_home_is_created_private(proxies, home):
    """Whoever reaches the socket can write to the knowledge base."""
    proxies.client()

    assert [stat.S_IMODE(p.stat().st_mode) for p in (home / ".akasha", proxies.run_dir)] \
        == [0o700, 0o700]


def test_a_readable_run_directory_is_closed_to_others(proxies):
    proxies.run_dir.mkdir(parents=True)
    proxies.run_dir.chmod(0o755)
    proxies.client()

    assert stat.S_IMODE(proxies.run_dir.stat().st_mode) == 0o700


def test_a_daemon_that_refuses_to_start_gives_its_reason(proxies):
    """The caller can still serve the session itself, and has to say why it did."""
    process = proxies.scripted("refuses")

    _, stderr = process.communicate(timeout=15)

    assert process.returncode == 1
    assert b"no such luck" in stderr


def test_a_daemon_that_never_listens_is_stopped(proxies):
    """Left alone, a slow starter would come up later as a second daemon nobody uses."""
    process = proxies.scripted("never listens", connect_timeout=1)

    process.communicate(timeout=15)

    assert process.returncode == 1
    [pid] = proxies.spawned()
    assert not _alive(pid)


def test_a_session_ends_cleanly_when_the_agent_closes_its_input(proxies):
    process = proxies.start()
    proxies.client(process)

    process.stdin.close()

    assert process.wait(10) == 0
    assert process.stderr.read() == b""


def test_a_client_that_sends_before_it_reads_is_not_blocked(proxies):
    """With a reply too big for the pipe still unread, a proxy that waited for it to be
    taken would stop reading, and the two would wait for each other forever."""
    client = proxies.client()
    doc = client.tool("knowledge_write", title="Long", body="x" * 600_000, repo="r")
    client.start("tools/call", {"name": "knowledge_get", "arguments": {
        "id": doc["id"], "max_chars": 600_000, "offset": 0}})
    until(lambda: False, 0.5)           # for the reply to fill the pipe
    sending = threading.Thread(target=client.start, daemon=True, args=(
        "tools/call", {"name": "knowledge_related", "arguments": {"feature": "y" * 600_000}}))
    sending.start()
    sending.join(10)

    assert not sending.is_alive(), "the client is stuck sending"
    ids = {json.loads(client.reader.readline())["id"] for _ in range(2)}
    assert ids == {client.last_id - 1, client.last_id}


def test_a_session_ends_even_with_a_reply_nobody_reads(proxies):
    """A client may wait for its server to exit before it reads what is left."""
    process = proxies.start()
    client = proxies.client(process)
    doc = client.tool("knowledge_write", title="Long", body="x" * 600_000, repo="r")
    client.start("tools/call", {"name": "knowledge_get", "arguments": {
        "id": doc["id"], "max_chars": 600_000, "offset": 0}})
    until(lambda: False, 0.5)           # for the reply to fill the pipe
    process.stdin.close()

    assert process.wait(10) == 0


def test_a_line_nested_too_deep_to_parse_does_not_end_the_session(proxies):
    client = proxies.client()
    client.writer.write(b'{"a":' + b"[" * 100_000 + b"]" * 100_000 + b"}\n")

    assert "result" in client.call("tools/list", {})


# --- losing the daemon -----------------------------------------------------------------

def test_a_search_in_flight_when_the_daemon_dies_is_still_answered(proxies):
    client = proxies.client()
    client.tool("knowledge_write", title="One", body="beta notes", repo="r")
    proxies.kill_with_pending(client, _tool("knowledge_search", query="beta", all_repos=True))

    reply, _ = _reply(client, client.last_id)

    assert "beta notes" in reply["result"]["content"][0]["text"]


def test_a_write_in_flight_when_the_daemon_dies_is_reported_and_never_repeated(proxies, home):
    """Nobody can tell whether it landed, and sending it again could apply it twice."""
    client = proxies.client()
    proxies.kill_with_pending(client, _tool("knowledge_write", title="One", body="text",
                                            repo="r"))

    reply, _ = _reply(client, client.last_id)

    assert reply["result"]["isError"] is True
    assert "may or may not have been applied" in reply["result"]["content"][0]["text"]
    assert "result" in client.call("tools/list", {}), "the session has to go on"
    assert list((home / ".akasha").glob("knowledge/**/*.md")) == []


def test_a_cancelled_request_is_not_sent_again(proxies):
    client = proxies.client()
    proxies.kill_with_pending(
        client, _tool("knowledge_search", query="beta"),
        lambda c: c.send({"jsonrpc": "2.0", "method": "notifications/cancelled",
                          "params": {"requestId": c.last_id}}))
    client.start("tools/list", {})

    _, before = _reply(client, client.last_id)

    assert before == []


def test_a_write_after_the_daemon_died_idle_is_simply_sent(proxies):
    """Nothing was in flight, so there is nothing to be unsure about."""
    client = proxies.client()
    os.kill(proxies.daemon_pid(), signal.SIGKILL)
    until(lambda: False, 0.3)           # for the proxy to see it go

    assert "id" in client.tool("knowledge_write", title="One", body="text", repo="r")


def test_a_session_whose_directory_was_deleted_still_gets_a_new_daemon(proxies, home):
    """Agents work in worktrees that are removed while they still run."""
    worktree = home / "worktree"
    worktree.mkdir()
    client = proxies.client(proxies.start(cwd=worktree))
    worktree.rmdir()
    os.kill(proxies.daemon_pid(), signal.SIGKILL)

    assert "result" in client.call("tools/list", {})


def test_a_request_that_kills_the_daemon_is_retried_once(proxies):
    """Otherwise one bad request restarts the daemon forever, under every session."""
    client = proxies.client(proxies.scripted("dies on a call"))

    reply = client.call("tools/call", {"name": "knowledge_related", "arguments": {}})

    assert reply["result"]["isError"] is True
    assert "akasha doctor" in reply["result"]["content"][0]["text"]
    assert len(proxies.spawned()) == 2
    assert "result" in client.call("tools/list", {}), "the session has to go on"


def test_an_exiting_daemon_that_hangs_up_on_a_new_session_is_replaced(proxies):
    """An idle daemon can take a connection in the moment it decides to leave."""
    client = proxies.client(proxies.scripted("hangs up first"))

    assert client.tool("knowledge_related") == "life 2"


def test_a_daemon_lost_before_it_answers_initialize_gives_one_answer(proxies):
    client = proxies.client(proxies.scripted("dies on initialize"))
    client.start("tools/call", {"name": "knowledge_related", "arguments": {}})

    _, before = _reply(client, client.last_id)

    assert before == [], "initialize was answered twice"
    assert proxies.received() == ["1 1 initialize", "2 1 initialize",
                                  "2 None notifications/initialized", "2 2 tools/call"]


def test_a_daemon_lost_between_the_two_handshake_messages_is_not_noticed(proxies):
    process = proxies.start()
    client = Client.__new__(Client)
    client.reader, client.writer, client.last_id = process.stdout, process.stdin, 0
    client.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                               "clientInfo": {"name": "test", "version": "1"}})
    os.kill(proxies.daemon_pid(), signal.SIGKILL)
    client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    assert "result" in client.call("tools/list", {})


def test_half_a_reply_never_reaches_the_agent(proxies):
    """The rest of it is lost, and the next message would be glued onto the half."""
    client = proxies.client(proxies.scripted("dies mid-reply"))

    assert client.tool("knowledge_related") == "life 2"


def test_a_daemon_that_cannot_come_back_fails_the_request_not_the_session(proxies):
    client = proxies.client()
    os.kill(proxies.daemon_pid(), signal.SIGKILL)
    lock = proxies.run_dir / "start.lock"
    lock.unlink()
    lock.mkdir()                        # opening it fails now

    failed = client.call("tools/call", {"name": "knowledge_get", "arguments": {}})
    lock.rmdir()

    assert "akasha doctor" in failed["result"]["content"][0]["text"]
    assert "result" in client.call("tools/list", {})


# --- what the proxy knows about the rest of akasha -------------------------------------

def test_every_tool_is_either_safe_to_repeat_or_not():
    """A new tool in neither set would be treated as a write without anyone deciding."""
    from akasha.mcp_server import TOOLS

    assert proxy.READ_TOOLS.isdisjoint(proxy.WRITE_TOOLS)
    assert proxy.READ_TOOLS | proxy.WRITE_TOOLS == set(TOOLS)


def test_the_proxy_and_the_daemon_use_the_same_lock():
    from akasha import daemon

    assert proxy.START_LOCK == daemon.START_LOCK


def test_the_proxy_loads_nothing_heavy():
    """There is one per session, so whatever it imports is paid for by every agent."""
    code = ("import sys; import akasha.proxy; "
            "print([m for m in ('mcp', 'numpy', 'sqlite3', 'akasha.cli', 'akasha.config')"
            " if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.stdout.strip() == "[]"


def test_the_build_changes_with_the_code_and_the_packages_but_not_with_bytecode(tmp_path):
    """A daemon must not serve code its proxy no longer matches, and a first import, which
    writes __pycache__ beside the packages, must not look like an upgrade."""
    package, installed = tmp_path / "akasha", tmp_path / "site-packages"
    package.mkdir()
    (package / "a.py").write_text("one")
    (installed / "mcp-2.3.0.dist-info").mkdir(parents=True)
    original = proxy._fingerprint(package, installed)

    (installed / "__pycache__").mkdir()
    (package / "__pycache__").mkdir()
    assert proxy._fingerprint(package, installed) == original

    (installed / "numpy-2.0.0.dist-info").mkdir()
    with_numpy = proxy._fingerprint(package, installed)
    (package / "a.py").write_text("another")
    assert len({original, with_numpy, proxy._fingerprint(package, installed)}) == 3


def test_a_socket_path_the_system_cannot_hold_is_a_reason_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / ("long" * 30)))

    assert "too long" in (proxy.run() or "")
