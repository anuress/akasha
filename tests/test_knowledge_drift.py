"""Concurrent-writer safety: an update must refuse, never clobber, when the file on
disk changed behind akasha's back, and must not lose an append made while it runs."""
import time

import pytest

from akasha.config import load_config
from akasha.db import connect
from akasha.knowledge import DriftRefusal, update, write


@pytest.fixture
def env(tmp_path):
    cfg = load_config(tmp_path / "absent.toml")
    cfg.knowledge_dir = tmp_path / "knowledge"
    cfg.knowledge_dir.mkdir()
    cfg.index_roots = []
    return connect(tmp_path / "s.db"), cfg


def _path(conn, doc_id):
    from pathlib import Path

    return Path(conn.execute("SELECT path FROM documents WHERE id=?", (doc_id,)).fetchone()["path"])


def test_update_refuses_when_file_drifted_behind_the_indexers_back(env):
    """A sibling agent wrote the file after the index; an update must not overwrite it.

    The refusal leaves the on-disk version untouched, copies it to a sibling backup,
    and the message names the backup and orders the only correct recovery: re-read the
    file and re-apply the change on top of the other writer's version."""
    conn, cfg = env
    doc_id = write(conn, cfg, "T", "## A\noriginal\n", repo="r")
    path = _path(conn, doc_id)
    indexed_mtime = conn.execute("SELECT mtime FROM documents WHERE id=?", (doc_id,)).fetchone()["mtime"]

    time.sleep(0.02)                     # a coarse- or fine-grained fs must see a new mtime
    path.write_text("## A\nsomeone else's edit\n")
    assert path.stat().st_mtime != indexed_mtime

    with pytest.raises(DriftRefusal) as exc_info:
        update(conn, cfg, doc_id, body="## A\nthe overwrite attempt\n")

    assert "re-read" in str(exc_info.value).lower()
    assert path.read_text() == "## A\nsomeone else's edit\n", \
        "the on-disk version must survive; the update must not replace it"

    backups = list((path.parent).glob(path.name + ".drift*"))
    assert len(backups) == 1, "a sibling backup of the on-disk version must exist"
    assert backups[0].read_text() == "## A\nsomeone else's edit\n"
    assert backups[0].name in str(exc_info.value), "the refusal must name the backup"


def test_own_write_then_update_does_not_trip_the_guard(env):
    """akasha's own write-then-reindex stores the mtime it wrote, so its own next update
    must pass the drift check — the guard is for other writers, not for akasha itself."""
    conn, cfg = env
    doc_id = write(conn, cfg, "T", "## A\nfirst\n", repo="r")
    path = _path(conn, doc_id)

    update(conn, cfg, doc_id, body="## A\nsecond\n")
    assert "## A\nsecond\n" in path.read_text()

    # The update's own reindex recorded the fresh mtime; a second update is untouched.
    update(conn, cfg, doc_id, body="## A\nthird\n")
    assert "## A\nthird\n" in path.read_text()

def test_an_append_during_an_update_is_kept(env, tmp_path, monkeypatch):
    """An update rewrites the whole file from what it read, so an append that lands in
    between, in another session, has to wait or be read; it was reported as saved."""
    import threading

    from akasha import knowledge

    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "Open at nine.", repo="sample-repo")
    render, sessions = knowledge.render, []

    def append_meanwhile(meta, body):
        monkeypatch.setattr(knowledge, "render", render)
        other = threading.Thread(target=lambda: knowledge.append(
            connect(tmp_path / "s.db"), cfg, doc_id, "Closed on holidays."))
        other.start()
        other.join(0.5)                 # time enough to finish, unless it has to wait
        sessions.append(other)
        return render(meta, body)

    monkeypatch.setattr(knowledge, "render", append_meanwhile)
    update(conn, cfg, doc_id, match="nine", replacement="ten")
    sessions[0].join(10)

    text = _path(conn, doc_id).read_text()
    assert "Open at ten." in text and "Closed on holidays." in text
