"""Every version of a document akasha writes stays recoverable from ~/.akasha/history.git."""
import fcntl
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

from akasha import doctor, history
from akasha.config import IndexRoot, load_config
from akasha.db import connect
from akasha.index import index_all, index_path
from akasha.knowledge import append, archive, purge, remove, restore, update, write


@pytest.fixture
def env(isolated_home):
    data = isolated_home / ".akasha"
    data.mkdir(mode=0o700)
    cfg = load_config(data / "config.toml")
    cfg.knowledge_dir.mkdir()
    return connect(cfg.db_path), cfg


def _git(cfg, *args):
    done = subprocess.run(
        ["git", "--git-dir", str(cfg.knowledge_dir.parent / "history.git"), *args],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def _path(conn, doc_id):
    return Path(conn.execute("SELECT path FROM documents WHERE id=?", (doc_id,)).fetchone()["path"])


def _versions(cfg, path):
    """The text of every recorded version of one file, newest first."""
    name = path.relative_to(cfg.knowledge_dir).as_posix()
    return [_git(cfg, "show", f"{rev}:{name}")
            for rev in _git(cfg, "log", "--diff-filter=AM", "--format=%H", "--", name).split()]


def _stored_bytes(cfg, name, rev="HEAD"):
    done = subprocess.run(
        ["git", "--git-dir", str(history.git_dir(cfg)), "show", f"{rev}:{name}"],
        capture_output=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_the_text_an_update_replaced_can_be_read_back(env):
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\nnine to five\n", repo="r")
    update(conn, cfg, doc_id, body="## A\nwrong\n")
    new, old = _versions(cfg, _path(conn, doc_id))
    assert "wrong" in new and "nine to five" in old


def test_each_kind_of_write_is_a_version_that_names_the_document(env):
    conn, cfg = env
    first = write(conn, cfg, "First", "## A\none\n", repo="r")
    second = write(conn, cfg, "Second", "## A\ntwo\n", repo="r")
    append(conn, cfg, second, "three")
    archive(conn, cfg, second)
    subjects = _git(cfg, "log", "--format=%s").splitlines()
    assert subjects[:3] == [f"update {second}", f"append {second}", f"write {second}"]
    assert len(_versions(cfg, _path(conn, first))) == 1


def test_an_edit_made_outside_akasha_is_kept_when_an_update_replaces_it(env):
    """The edit is indexed, so the drift check lets the update through, and only the
    history can still have the text."""
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\nfirst\n", repo="r")
    path = _path(conn, doc_id)
    path.write_text(path.read_text().replace("first", "typed by hand"))
    index_path(conn, cfg, path, "native", root=None, force=True)
    update(conn, cfg, doc_id, body="## A\nlast\n")
    assert any("typed by hand" in text for text in _versions(cfg, path))


def test_documents_older_than_the_history_are_in_its_first_version(env):
    """An existing knowledge base must be covered before its next change, not after."""
    conn, cfg = env
    path = cfg.knowledge_dir / "old.md"
    path.write_text("---\ntitle: Old\n---\n\n## A\nfrom before\n")
    index_all(conn, cfg)
    doc_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
    update(conn, cfg, doc_id, body="## A\nafter\n")
    new, old = _versions(cfg, path)
    assert "from before" in old and "after" in new


def test_a_removed_document_leaves_the_history_tree_and_restore_brings_it_back(env):
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    remove(conn, cfg, doc_id)
    assert _git(cfg, "ls-tree", "-r", "--name-only", "HEAD") == ""
    restore(conn, cfg, doc_id)
    assert _git(cfg, "ls-tree", "-r", "--name-only", "HEAD").strip().endswith("opening-hours.md")


def test_an_append_to_another_tools_file_is_not_recorded(env, tmp_path):
    """The history covers the knowledge directory; an indexed root is someone else's."""
    conn, cfg = env
    root = tmp_path / "notes"
    root.mkdir()
    (root / "note.md").write_text("# Note\n\nbody\n")
    cfg.index_roots = [IndexRoot(path=str(root), source="notes", writable=True)]
    index_all(conn, cfg)
    append(conn, cfg, conn.execute("SELECT id FROM documents").fetchone()["id"], "more")
    assert "more" in (root / "note.md").read_text()
    assert not conn.execute("SELECT 1 FROM events WHERE kind='history.failed'").fetchone()
    assert not (cfg.knowledge_dir.parent / "history.git").exists()


def test_parallel_writers_all_land_with_a_version_each(env):
    """Sessions share one history, and git refuses a commit while another holds its lock."""
    conn, cfg = env
    doc_id = write(conn, cfg, "Shared", "## A\nstart\n", repo="r")
    failures = []

    def work(n):
        mine = connect(cfg.db_path)
        try:
            append(mine, cfg, doc_id, f"line-{n}")
            write(mine, cfg, f"Own {n}", f"## A\nown {n}\n", repo="r")
        except Exception as exc:                                     # noqa: BLE001
            failures.append(exc)
        finally:
            mine.close()

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert failures == []
    assert not conn.execute("SELECT payload FROM events WHERE kind='history.failed'").fetchall()
    latest = _versions(cfg, _path(conn, doc_id))[0]
    assert all(f"line-{n}" in latest for n in range(6))
    assert len(_git(cfg, "ls-tree", "-r", "--name-only", "HEAD").split()) == 7


def test_a_write_succeeds_and_the_failure_is_reported_when_history_is_broken(env, isolated_home):
    conn, cfg = env
    (cfg.knowledge_dir.parent / "history.git").write_text("not a repository")
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    update(conn, cfg, doc_id, body="## A\nnew\n")
    assert "new" in _path(conn, doc_id).read_text()
    found = [f for f in doctor.check(cfg, conn, home=isolated_home) if f.kind == "history"]
    assert [f.severity for f in found] == ["error", "note"]
    assert "cannot be read" in found[0].detail


def test_doctor_shows_failed_versions_when_the_repository_does_not_exist(
        env, isolated_home):
    from akasha.events import emit

    conn, cfg = env
    emit(conn, "history.failed", document="k_x", error="could not create")
    found = [f for f in doctor.check(cfg, conn, home=isolated_home) if f.kind == "history"]
    assert [f.severity for f in found] == ["note"]
    assert "could not create" in found[0].detail


def test_without_git_writes_work_and_doctor_says_there_is_no_history(env, isolated_home, monkeypatch):
    conn, cfg = env
    monkeypatch.setenv("PATH", "")
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    update(conn, cfg, doc_id, body="## A\nnew\n")
    assert not conn.execute("SELECT 1 FROM events WHERE kind='history.failed'").fetchone()
    found = [f for f in doctor.check(cfg, conn, home=isolated_home) if f.kind == "history"]
    assert [f.severity for f in found] == ["note"]
    assert "git" in found[0].detail


def test_doctor_counts_the_versions(env, isolated_home):
    conn, cfg = env
    write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    found = [f for f in doctor.check(cfg, conn, home=isolated_home) if f.kind == "history"]
    assert [f.severity for f in found] == ["info"]


def test_the_users_git_settings_and_environment_do_not_reach_the_history(
        env, isolated_home, tmp_path, monkeypatch):
    """Signing, an ignore list or a missing name would stop versions being recorded, and
    inside a git hook GIT_DIR would send them to the project's repository."""
    conn, cfg = env
    (isolated_home / ".gitignore-all").write_text("*.md\n")
    (isolated_home / ".gitconfig").write_text(
        "[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = /nonexistent\n"
        f"[core]\n\texcludesFile = {isolated_home}/.gitignore-all\n[user]\n\tuseConfigOnly = true\n")
    project = tmp_path / "project"
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    monkeypatch.setenv("GIT_DIR", str(project / ".git"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(project / ".git" / "index"))
    doc_id = write(conn, cfg, "Opening hours", "## A\none\n", repo="r")
    update(conn, cfg, doc_id, body="## A\ntwo\n")
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_INDEX_FILE")
    assert len(_versions(cfg, _path(conn, doc_id))) == 2
    assert not (project / ".git" / "index").exists()


def test_a_lock_left_by_a_killed_git_does_not_stop_the_history_for_good(env):
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\none\n", repo="r")
    repo = history.git_dir(cfg)
    branch = _git(cfg, "symbolic-ref", "--short", "HEAD").strip()
    locks = [repo / "index.lock", repo / "HEAD.lock",
             repo / "refs" / "heads" / f"{branch}.lock"]
    for lock in locks:
        lock.write_text("")
        os.utime(lock, (1, 1))
    update(conn, cfg, doc_id, body="## A\ntwo\n")
    assert len(_versions(cfg, _path(conn, doc_id))) == 2
    assert not any(lock.exists() for lock in locks)
    fresh = repo / "index.lock"
    fresh.write_text("")
    history._clear_dead_lock(cfg)
    assert fresh.exists()


def test_purge_says_that_the_history_still_has_the_text(env, capsys):
    """Someone purging a leaked secret would otherwise believe it is gone."""
    from akasha.cli import main

    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    remove(conn, cfg, doc_id)
    main(["knowledge", "purge", "--yes"])
    out = capsys.readouterr().out
    assert "purged 1" in out and "history.git" in out


def _pre_history_document(conn, cfg):
    path = cfg.knowledge_dir / "old.md"
    path.write_text("---\ntitle: Old\n---\n\n## A\nfrom before\n")
    index_all(conn, cfg)
    doc_id = conn.execute("SELECT id FROM documents").fetchone()["id"]
    return doc_id, path


def test_first_append_to_a_document_older_than_the_history_keeps_the_old_text(env):
    conn, cfg = env
    doc_id, path = _pre_history_document(conn, cfg)
    append(conn, cfg, doc_id, "more")
    versions = _versions(cfg, path)
    assert len(versions) >= 2
    new, old = versions[:2]
    assert "more" in new and "from before" in old


def test_first_remove_of_a_document_older_than_the_history_keeps_the_old_text(env):
    conn, cfg = env
    doc_id, path = _pre_history_document(conn, cfg)
    remove(conn, cfg, doc_id)
    assert any("from before" in text for text in _versions(cfg, path))


def test_a_first_new_write_records_start_then_the_write(env):
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    subjects = list(reversed(_git(cfg, "log", "--format=%s").splitlines()))
    assert subjects == ["start", f"write {doc_id}"]


def test_the_first_commit_holds_only_indexable_documents(env):
    conn, cfg = env
    cfg.deny_files = [*cfg.deny_files, "secret-*.md"]
    (cfg.knowledge_dir / ".env").write_text("TOKEN=value\n")
    (cfg.knowledge_dir / "secret-notes.md").write_text("# Secret\n")
    (cfg.knowledge_dir / "old.md").write_text("# Old\n\nbody\n")
    (cfg.knowledge_dir / "old.md.drift").write_text("# Drift\n")
    outside = cfg.knowledge_dir.parent / "outside.md"
    outside.write_text("# Outside\n")
    (cfg.knowledge_dir / "linked.md").symlink_to(outside)
    write(conn, cfg, "Ordinary", "## A\nbody\n", repo="r")
    first = _git(cfg, "ls-tree", "-r", "--name-only", "HEAD~1").splitlines()
    assert first == ["old.md"]
    tracked = _git(cfg, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert "old.md" in tracked
    assert any(name.endswith("ordinary.md") for name in tracked)
    assert ".env" not in tracked
    assert "secret-notes.md" not in tracked
    assert "old.md.drift" not in tracked
    assert "linked.md" not in tracked


def test_update_commits_observe_the_limits_and_transaction(env, monkeypatch):
    assert getattr(history, "AFTER_WRITE_LIMIT", None) == 10.0
    assert getattr(history, "IN_TRANSACTION_LIMIT", None) == 2.0
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\none\n", repo="r")
    monkeypatch.setattr(history, "AFTER_WRITE_LIMIT", 7.0)
    monkeypatch.setattr(history, "IN_TRANSACTION_LIMIT", 1.5)
    calls = []
    real = history.record

    def spy(cfg_arg, path, message, limit=None):
        calls.append((message, limit, conn.in_transaction))
        if limit is None:
            return real(cfg_arg, path, message)
        return real(cfg_arg, path, message, limit=limit)

    monkeypatch.setattr(history, "record", spy)
    update(conn, cfg, doc_id, body="## A\ntwo\n")
    assert calls == [(f"found {doc_id}", 1.5, True),
                     (f"update {doc_id}", 7.0, False)]


def test_update_lands_and_reports_when_another_session_holds_the_history_lock(
        env, monkeypatch):
    assert getattr(history, "AFTER_WRITE_LIMIT", None) == 10.0
    assert getattr(history, "IN_TRANSACTION_LIMIT", None) == 2.0
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\none\n", repo="r")
    monkeypatch.setattr(history, "AFTER_WRITE_LIMIT", 0.05)
    monkeypatch.setattr(history, "IN_TRANSACTION_LIMIT", 0.05)
    lock = cfg.knowledge_dir.parent / "history.lock"
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        update(conn, cfg, doc_id, body="## A\ntwo\n")
    assert "two" in _path(conn, doc_id).read_text()
    rows = conn.execute("SELECT payload FROM events WHERE kind='history.failed'").fetchall()
    assert rows
    assert any("lock" in json.loads(row["payload"])["error"] for row in rows)


def test_a_git_that_hangs_returns_a_reason_soon_after_the_limit(
        env, tmp_path, monkeypatch):
    assert getattr(history, "AFTER_WRITE_LIMIT", None) == 10.0
    assert getattr(history, "IN_TRANSACTION_LIMIT", None) == 2.0
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "git"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    limit = 0.05
    monkeypatch.setattr(history, "AFTER_WRITE_LIMIT", limit)
    started = time.monotonic()
    reason = history.record(cfg, _path(conn, doc_id), f"update {doc_id}")
    elapsed = time.monotonic() - started
    assert reason is not None
    assert "timed out" in reason
    assert elapsed < limit + history.KILL_GRACE + 0.5


def test_a_write_succeeds_and_doctor_reports_when_git_is_slow(
        env, isolated_home, tmp_path, monkeypatch):
    conn, cfg = env
    write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "git"
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    with monkeypatch.context() as patch:
        patch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
        patch.setattr(history, "AFTER_WRITE_LIMIT", 0.05)
        doc_id = write(conn, cfg, "Second", "## A\nmore\n", repo="r")
    assert "more" in _path(conn, doc_id).read_text()
    found = [f for f in doctor.check(cfg, conn, home=isolated_home) if f.kind == "history"]
    assert [f.severity for f in found] == ["info", "note"]
    assert "timed out" in found[1].detail


def test_a_write_succeeds_and_doctor_reports_when_the_history_cannot_be_created(
        env, isolated_home):
    conn, cfg = env
    (cfg.knowledge_dir.parent / "history.git.new").write_text("blocked")
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    assert "text" in _path(conn, doc_id).read_text()
    found = [f for f in doctor.check(cfg, conn, home=isolated_home) if f.kind == "history"]
    assert [f.severity for f in found] == ["note"]
    assert "NotADirectoryError" in found[0].detail


def test_first_write_creates_a_missing_knowledge_directory_and_history(env):
    conn, cfg = env
    cfg.knowledge_dir.rmdir()
    assert not cfg.knowledge_dir.exists()
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    subjects = list(reversed(_git(cfg, "log", "--format=%s").splitlines()))
    assert subjects == ["start", f"write {doc_id}"]
    assert not conn.execute("SELECT 1 FROM events WHERE kind='history.failed'").fetchone()


def test_a_timed_out_git_does_not_wait_for_a_child_holding_the_pipes(
        env, tmp_path, monkeypatch):
    conn, cfg = env
    doc_id = write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "marker"
    fake = bin_dir / "git"
    fake.write_text(
        "#!/bin/sh\n"
        "echo ran > \"$FAKE_GIT_MARKER\"\n"
        "if [ -n \"$FAKE_GIT_WARMUP\" ]; then exit 0; fi\n"
        "sleep 5 &\n"
        "wait\n")
    fake.chmod(0o755)
    warm = tmp_path / "warm"
    subprocess.run(
        [str(fake)], check=True,
        env={**os.environ, "FAKE_GIT_MARKER": str(warm), "FAKE_GIT_WARMUP": "1"})
    assert warm.exists()
    monkeypatch.delenv("FAKE_GIT_WARMUP", raising=False)
    monkeypatch.setenv("FAKE_GIT_MARKER", str(marker))
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    limit = 0.5
    monkeypatch.setattr(history, "AFTER_WRITE_LIMIT", limit)
    started = time.monotonic()
    reason = history.record(cfg, _path(conn, doc_id), f"update {doc_id}")
    elapsed = time.monotonic() - started
    assert marker.exists()
    assert reason is not None and "timed out" in reason
    assert elapsed < limit + history.KILL_GRACE + 1.0


@pytest.mark.parametrize("source", ["global", "local"])
def test_git_attributes_cannot_change_stored_bytes(
        env, isolated_home, monkeypatch, source):
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    conn, cfg = env
    if source == "global":
        global_attrs = isolated_home / ".config" / "git" / "attributes"
        global_attrs.parent.mkdir(parents=True)
        global_attrs.write_text("* text eol=lf\n")
    else:
        (cfg.knowledge_dir / ".gitattributes").write_text(
            "*.md working-tree-encoding=latin1\n")
    data = "---\r\ntitle: CRLF\r\n---\r\n\r\n## A\r\ncafé\r\n".encode("utf-8")
    (cfg.knowledge_dir / "crlf.md").write_bytes(data)
    write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    assert _stored_bytes(cfg, "crlf.md") == data
    assert not conn.execute("SELECT 1 FROM events WHERE kind='history.failed'").fetchone()


def test_a_write_to_a_denied_file_name_is_not_committed(env):
    conn, cfg = env
    cfg.deny_files = [*cfg.deny_files, "*secret*"]
    write(conn, cfg, "Secret notes", "## A\nbody\n", repo="r")
    files = list((cfg.knowledge_dir / "r").glob("*.md"))
    assert len(files) == 1 and files[0].exists()
    tracked = _git(cfg, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert not any("secret" in name for name in tracked)
    assert not conn.execute("SELECT 1 FROM events WHERE kind='history.failed'").fetchone()


def test_record_skips_a_symlink(env):
    conn, cfg = env
    write(conn, cfg, "Opening hours", "## A\ntext\n", repo="r")
    outside = cfg.knowledge_dir.parent / "outside.md"
    outside.write_text("# Outside\n")
    link = cfg.knowledge_dir / "linked.md"
    link.symlink_to(outside)
    assert history.record(cfg, link, "write k_x") is None
    tracked = _git(cfg, "ls-tree", "-r", "--name-only", "HEAD").splitlines()
    assert "linked.md" not in tracked
