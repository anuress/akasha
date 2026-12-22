"""One process can serve several agents, so nothing one session does may show in another."""
import contextvars
import subprocess
import threading
from pathlib import Path

import pytest

from akasha import mcp_server, session
from akasha.config import load_config
from akasha.db import connect
from akasha.mcp_server import call_tool
from akasha.session import Session


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = load_config(tmp_path / "absent.toml")
    cfg.knowledge_dir = tmp_path / "knowledge"
    cfg.knowledge_dir.mkdir()
    cfg.index_roots = []
    conn = connect(tmp_path / "s.db")
    monkeypatch.setattr("akasha.mcp_server._ctx", lambda: (conn, cfg))
    return conn, cfg


def _in(agent: Session, name: str, args: dict):
    """Call a tool as the given session, leaving the caller's own context alone."""
    def run():
        session.current.set(agent)
        return call_tool(name, args)

    return contextvars.copy_context().run(run)


def _checkout(path: Path) -> Path:
    path.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    return path


def _big_document() -> dict:
    body = "intro line\n\n## First\nalpha " + "a" * 4000 + "\n\n## Second\nbeta " + "b" * 5000
    return call_tool("knowledge_write", {"title": "Big", "body": body, "repo": "r"})


def test_one_sessions_search_adds_no_sections_to_anothers_read(env, tmp_path):
    """The matched sections answer a question the other agent never asked."""
    doc = _big_document()
    searcher, other = Session(tmp_path), Session(tmp_path)
    _in(searcher, "knowledge_search", {"q": "beta", "all_repos": True})

    own = _in(searcher, "knowledge_get", {"id": doc["id"]})
    others = _in(other, "knowledge_get", {"id": doc["id"]})

    assert [s["section"] for s in own["sections"]] == [2]
    assert "sections" not in others


def test_each_session_writes_to_the_repo_of_its_own_checkout(env, tmp_path):
    """The process's directory says nothing about where a session's agent works."""
    first = Session(_checkout(tmp_path / "sample-repo"))
    second = Session(_checkout(tmp_path / "other-repo"))

    repos = [_in(agent, "knowledge_write", {"title": title, "body": "text"})["repo"]
             for agent, title in ((first, "One"), (second, "Two"))]

    assert repos == ["sample-repo", "other-repo"]


def test_a_relative_feed_path_and_its_repo_come_from_the_sessions_checkout(env, tmp_path):
    """An agent names a file as it sees it, from its own directory."""
    checkout = _checkout(tmp_path / "sample-repo")
    (checkout / "prices.csv").write_text("item,note\nbolt,Brass fastener\n")

    result = _in(Session(checkout), "knowledge_feed",
                 {"path": "prices.csv", "name": "prices", "settings": {"key": "item"}})

    assert result.get("repo") == "sample-repo", result


def test_overlapping_searches_can_expire_the_same_entry(tmp_path):
    """One session's tool calls run in parallel, so two sweeps can both see an old entry;
    the slower one must not fail because the faster one already dropped it."""
    both_looking = threading.Barrier(2)

    class SlowToSweep(dict):
        def items(self):
            seen = list(super().items())
            try:
                both_looking.wait(timeout=0.3)
            except threading.BrokenBarrierError:
                pass                    # the sweeps were kept apart, which is the point
            return seen

    agent = Session(tmp_path, recent=SlowToSweep(old=(float("-inf"), [1])))
    failures = []

    def sweep():
        session.current.set(agent)
        try:
            mcp_server._remember([], {})
        except KeyError as exc:
            failures.append(exc)

    threads = [threading.Thread(target=sweep) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)

    assert failures == []
    assert dict.__len__(agent.recent) == 0
