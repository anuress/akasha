"""What belongs to one agent session, so that a process can serve several."""
from __future__ import annotations

import contextvars
import threading
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Session:
    cwd: Path
    # Document id to (when, section numbers) for the searches this session made.
    recent: dict[str, tuple[float, list[int]]] = field(default_factory=dict)
    # Tools run in worker threads, so one session's searches can overlap.
    lock: threading.Lock = field(default_factory=threading.Lock)


# None outside a session, as in the CLI: nothing is remembered there.
current: contextvars.ContextVar[Session | None] = contextvars.ContextVar(
    "akasha_session", default=None)


def cwd() -> Path:
    """The directory the calling agent works in, which is the process's own only when no
    session says otherwise."""
    session = current.get()
    return session.cwd if session is not None else Path.cwd()
