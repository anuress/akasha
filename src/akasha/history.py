"""Every version of the documents akasha writes, in a git repository beside them.

The index can be rebuilt from the files, but an update overwrites the file itself. The
repository sits next to the knowledge directory rather than inside it, so it neither
collides with one the user keeps there nor makes the directory look like a project.
"""
from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from akasha.config import Config
from akasha.security import is_denied

# One commit after a write waits this long for the lock and every git command together,
# then goes without a version of its own; the next change records what is there.
AFTER_WRITE_LIMIT = 10.0
# The commit inside update's transaction must not hold the database write lock for long.
IN_TRANSACTION_LIMIT = 2.0
# Also the first commit, which holds every existing document.
START_TIMEOUT = 60.0
# How long a timed-out git gets to handle SIGTERM before it is killed.
KILL_GRACE = 0.5


def git_dir(cfg: Config) -> Path:
    return cfg.knowledge_dir.parent / "history.git"


def available() -> bool:
    return shutil.which("git") is not None


def _remaining(deadline: float) -> float:
    return deadline - time.monotonic()


def _git(cfg: Config, *args: str, timeout: float, repo: Path | None = None,
         ok: tuple[int, ...] = (0,), stdin: str | None = None) -> subprocess.CompletedProcess:
    if timeout <= 0:
        raise TimeoutError(f"git {args[0]}: time limit reached")
    # Nothing of the user's git setup may reach this repository: signing or a global ignore
    # list would stop versions being recorded, and inside a git hook GIT_DIR names another
    # repository.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "LC_ALL": "C",
            "GIT_DIR": str(repo or git_dir(cfg)), "GIT_WORK_TREE": str(cfg.knowledge_dir),
            "GIT_AUTHOR_NAME": "akasha", "GIT_AUTHOR_EMAIL": "akasha@localhost",
            "GIT_COMMITTER_NAME": "akasha", "GIT_COMMITTER_EMAIL": "akasha@localhost"}
    proc = subprocess.Popen(
        ["git", *args], cwd=cfg.knowledge_dir, env=env, text=True,
        stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=KILL_GRACE)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        raise TimeoutError(f"git {args[0]}: timed out after {timeout:.1f}s") from None
    done = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    if done.returncode not in ok:
        raise RuntimeError(f"git {args[0]}: {(done.stderr or done.stdout).strip()}")
    return done


@contextmanager
def _locked(cfg: Config, deadline: float):
    """One committer at a time: git fails instead of waiting when another holds its lock."""
    with open(cfg.knowledge_dir.parent / "history.lock", "a") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("another session held the history lock") from None
                time.sleep(min(0.01, remaining))
        yield


def _trackable(path: Path, cfg: Config) -> bool:
    """True when the history may record this path: a markdown file, not a link, not denied."""
    return (path.suffix.lower() == ".md" and not path.is_symlink()
            and not is_denied(path, cfg))


def _indexable(cfg: Config) -> list[str]:
    """The knowledge-directory documents the indexer would accept."""
    root = cfg.knowledge_dir
    names = []
    for folder, _dirs, files in os.walk(root):
        for filename in files:
            path = Path(folder) / filename
            if not path.is_file() or not _trackable(path, cfg):
                continue
            names.append(path.relative_to(root).as_posix())
    return sorted(names)


def _start(cfg: Config, deadline: float) -> None:
    """Create the repository with every document already there. Built under another name
    and renamed, so one cut off halfway is never taken for a finished one."""
    repo = git_dir(cfg)
    building = repo.with_name("history.git.new")
    if building.exists():
        shutil.rmtree(building)
    _git(cfg, "init", "-q", "--template=", repo=building,
         timeout=_remaining(deadline))
    info = building / "info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "attributes").write_text("* -text -ident -filter -working-tree-encoding\n")
    names = _indexable(cfg)
    if names:
        _git(cfg, "update-index", "-z", "--add", "--remove", "--stdin", repo=building,
             stdin="\0".join(names) + "\0", timeout=_remaining(deadline))
    _git(cfg, "commit", "-q", "--allow-empty", "-m", "start", repo=building,
         timeout=_remaining(deadline))
    building.rename(repo)


def _clear_dead_lock(cfg: Config) -> None:
    """A git killed mid-write leaves its lock behind, which would fail every later commit.
    Commits here take seconds and are serialised, so an old lock has no owner."""
    repo = git_dir(cfg)
    locks = [repo / "index.lock", repo / "HEAD.lock",
             *repo.glob("refs/heads/*.lock")]
    for lock in locks:
        try:
            if time.time() - lock.stat().st_mtime > START_TIMEOUT:
                lock.unlink()
        except FileNotFoundError:
            pass


def start(cfg: Config) -> str | None:
    """Create the repository with every document already there, once. Returns why it could
    not, or None.

    Runs before a change touches a file, so a document that predates the history is in its
    first version rather than only in the version that replaced it.
    """
    if not available() or git_dir(cfg).exists():
        return None
    deadline = time.monotonic() + START_TIMEOUT
    try:
        cfg.knowledge_dir.mkdir(parents=True, exist_ok=True)
        with _locked(cfg, deadline):
            if not git_dir(cfg).exists():
                _start(cfg, deadline)
    except Exception as exc:                                             # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def record(cfg: Config, path: Path, message: str, limit: float | None = None) -> str | None:
    """Commit `path` as it is on disk, present or gone. Returns why it could not, or None.

    Never raises: the document is already written, and a missing version must not turn that
    into a failure. Without git there is no history, which `akasha doctor` reports.
    """
    if not path.is_relative_to(cfg.knowledge_dir) or not available():
        return None
    if not _trackable(path, cfg):
        return None
    if not git_dir(cfg).exists():
        return None
    if limit is None:
        limit = AFTER_WRITE_LIMIT
    deadline = time.monotonic() + limit
    try:
        with _locked(cfg, deadline):
            if not git_dir(cfg).exists():
                return None
            _clear_dead_lock(cfg)
            name = path.relative_to(cfg.knowledge_dir).as_posix()
            _git(cfg, "update-index", "-z", "--add", "--remove", "--stdin",
                 stdin=name + "\0", timeout=_remaining(deadline))
            if _git(cfg, "diff", "--cached", "--quiet", ok=(0, 1),
                    timeout=_remaining(deadline)).returncode:
                _git(cfg, "commit", "-q", "-m", message, timeout=_remaining(deadline))
    except Exception as exc:                                             # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def count(cfg: Config) -> int:
    """How many versions are recorded. Raises when the repository cannot be read."""
    return int(_git(cfg, "rev-list", "--count", "HEAD", timeout=AFTER_WRITE_LIMIT).stdout)
