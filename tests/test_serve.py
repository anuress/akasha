"""`akasha serve` as an agent's configuration runs it: through the shared daemon where that
works, and on its own, saying so, where it does not."""
import json
import os
import signal
import subprocess
import sys

import pytest
from serving import Client, home, until  # noqa: F401 - home is a fixture

from akasha.db import connect

# Runs the entry point after `patch`, which breaks one thing the daemon needs.
PATCHED = """
import sys, types
from akasha import __main__ as entry, proxy
real_run = proxy.run
{patch}
sys.argv = ["akasha", "serve"]
sys.exit(entry.main())
"""
SLEEPER = "proxy._command = lambda path: [sys.executable, '-c', 'import time; time.sleep(60)']"
REFUSER = "proxy._command = lambda path: [sys.executable, '-c', 'raise SystemExit(\"no luck\")']"


@pytest.fixture
def serve(home):
    started = []

    def start(*command) -> subprocess.Popen:
        process = subprocess.Popen(
            [sys.executable, *command], cwd=home, env={**os.environ, "HOME": str(home)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        started.append(process)
        return process

    yield start
    for process in started:
        process.kill()
        process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
    for pid_file in home.glob(".akasha/run/*.pid"):
        os.kill(int(pid_file.read_text()), signal.SIGKILL)


def _daemons(home) -> list:
    return list(home.glob(".akasha/run/*.pid"))


def _fallbacks(home) -> list[str]:
    conn = connect(home / ".akasha" / "akasha.db")
    rows = conn.execute("SELECT payload FROM events WHERE kind = 'serve.fallback'").fetchall()
    return [json.loads(row["payload"])["reason"] for row in rows]


def _stderr_after_exit(process) -> str:
    process.stdin.close()
    process.wait(15)
    return process.stderr.read().decode()


def test_serve_answers_through_the_shared_daemon(serve, home):
    process = serve("-m", "akasha", "serve")
    client = Client(process.stdout, process.stdin)

    assert len(client.call("tools/list", {})["result"]["tools"]) == 14
    assert len(_daemons(home)) == 1


@pytest.mark.parametrize("patch, reason", [
    ("proxy.sys = types.SimpleNamespace(platform='win32', prefix='')", "Unix sockets"),
    ("proxy.socket = types.SimpleNamespace()", "Unix sockets"),
    ("proxy.MAX_SOCKET_PATH = 5", "too long"),
    (REFUSER, "no luck"),
    (SLEEPER + "; proxy.run = lambda: real_run(connect_timeout=1)", "did not answer"),
    ("proxy._command = lambda path: ['/nonexistent/python']", "/nonexistent/python"),
], ids=["windows", "no-af-unix", "long-path", "refuses", "silent", "cannot-spawn"])
def test_a_session_without_a_daemon_is_served_alone_and_says_why(serve, home, patch, reason):
    """The agent must still get its tools, and nobody may be left thinking the memory is
    shared when it is not."""
    process = serve("-c", PATCHED.format(patch=patch))
    client = Client(process.stdout, process.stdin)

    assert len(client.call("tools/list", {})["result"]["tools"]) == 14
    [recorded] = _fallbacks(home)
    assert reason in recorded
    assert reason in _stderr_after_exit(process)
    assert _daemons(home) == []


def test_a_fallback_that_cannot_be_recorded_is_printed_and_still_serves(serve, home):
    """A broken database is one more reason to need the tools, `doctor` above all."""
    broken = ("import akasha.events\n"
              "def emit(*a, **k): raise RuntimeError('event table gone')\n"
              "akasha.events.emit = emit\n" + REFUSER)
    process = serve("-c", PATCHED.format(patch=broken))

    assert "result" in Client(process.stdout, process.stdin).call("tools/list", {})
    assert "event table gone" in _stderr_after_exit(process)


def test_serve_starts_in_a_directory_that_was_deleted(serve, home):
    """Agents are restarted in worktrees that are already gone. There is no repo to derive
    there, not even that of a home which is a checkout itself, and that is no reason to be
    without the tools."""
    subprocess.run(["git", "init", "-q"], cwd=home, check=True)
    (home / "gone").mkdir()
    process = serve("-c", "import os, sys; os.chdir('gone'); os.rmdir('../gone'); "
                          "sys.argv = ['akasha', 'serve']; "
                          "from akasha.__main__ import main; sys.exit(main())")

    written = Client(process.stdout, process.stdin).tool(
        "knowledge_write", title="One", body="text")

    assert written["repo"] != home.name


def test_everything_but_a_bare_serve_goes_to_the_cli(serve, home):
    process = serve("-m", "akasha", "serve", "--help")
    out, _ = process.stdout.read(), process.wait(15)

    assert b"usage: akasha serve" in out
    assert _daemons(home) == []


def test_doctor_run_as_a_command_finds_the_daemon_serve_started(serve, home):
    """The two compute the socket's name separately, so they have to agree."""
    process = serve("-m", "akasha", "serve")
    Client(process.stdout, process.stdin)

    out = serve("-m", "akasha", "doctor").stdout.read().decode()

    assert f"running (pid {_daemons(home)[0].read_text()})" in out
