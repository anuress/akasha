"""One server process for every agent session, so the embedding model and the MCP library
are in memory once. Started by the proxy that `akasha serve` runs, as
`python -m akasha.daemon <socket>`; its pid and log files sit beside the socket.

A connection opens with one line of ours, `{"cwd": ...}`. Every line after it is the
client's own MCP traffic.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import IO

import anyio
from mcp.shared.message import SessionMessage
from mcp.types import jsonrpc_message_adapter

from akasha import gitctx, mcp_server, session

IDLE_SECONDS = 600
START_LOCK = "start.lock"
# asyncio's own limit is 64 KB, less than many documents.
MAX_LINE_BYTES = 64 * 1024 * 1024


def _mcp_loop(server):
    """The library's loop for one connection. Not public API, whose only entry points own
    the process's stdio or open a port."""
    low = getattr(server, "_lowlevel_server", None)
    if not (hasattr(low, "run") and hasattr(low, "create_initialization_options")):
        raise SystemExit("the installed mcp library cannot serve several sessions from one "
                         "process (its private _lowlevel_server changed)")
    return low


async def _receive(reader: asyncio.StreamReader, incoming) -> None:
    async with incoming:
        try:
            while line := await reader.readline():
                try:
                    message = SessionMessage(
                        jsonrpc_message_adapter.validate_json(line, by_name=False))
                except ValueError as exc:
                    message = exc           # the loop reports it to the client
                await incoming.send(message)
        except (ConnectionError, ValueError, anyio.BrokenResourceError) as exc:
            # Gone, or a line over the limit, after which the stream cannot be re-read.
            print(f"akasha: connection ended: {type(exc).__name__}: {exc}", file=sys.stderr)


async def _send(writer: asyncio.StreamWriter, outgoing) -> None:
    async with outgoing:
        async for item in outgoing:
            line = item.message.model_dump_json(by_alias=True, exclude_unset=True)
            try:
                writer.write(line.encode() + b"\n")
                await writer.drain()
            except ConnectionError:
                pass            # the client left; its running calls still have to finish


async def _converse(low, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    hello = await reader.readline()
    if not hello:
        return                  # a probe: doctor asking whether anyone listens
    cwd = Path(json.loads(hello)["cwd"])
    gitctx.forget_root(cwd)
    # Each connection runs in a task of its own, so this reaches only its own calls.
    session.current.set(session.Session(cwd))
    to_loop, from_client = anyio.create_memory_object_stream(0)
    to_client, from_loop = anyio.create_memory_object_stream(0)
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(_receive, reader, to_loop)
        tasks.start_soon(_send, writer, from_loop)
        await low.run(from_client, to_client, low.create_initialization_options())


def _try_lock(path: Path) -> IO[str] | None:
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


async def run(socket_path: str | Path, idle_seconds: float = IDLE_SECONDS) -> None:
    """Serve until nobody has been connected for `idle_seconds`."""
    socket_path = Path(socket_path)
    pid_file = socket_path.with_suffix(".pid")
    low = _mcp_loop(mcp_server.build_server())
    connected = 0
    idle_since = time.monotonic()

    async def serve_client(reader, writer) -> None:
        nonlocal connected, idle_since
        connected += 1
        try:
            await _converse(low, reader, writer)
        finally:
            # Reached only once the client's running calls are done, so a write that
            # outlives its client still counts as someone being connected.
            writer.close()
            connected -= 1
            idle_since = time.monotonic()

    listener = await asyncio.start_unix_server(serve_client, socket_path, limit=MAX_LINE_BYTES)
    pid_file.write_text(str(os.getpid()))
    mcp_server._warm_embedder()

    while True:
        left = idle_since + idle_seconds - time.monotonic()
        if connected or left > 0:
            await asyncio.sleep(left if left > 0 else idle_seconds)
            continue
        # A proxy holds this lock while it starts or looks for a daemon.
        lock = _try_lock(socket_path.with_name(START_LOCK))
        if lock is None:
            await asyncio.sleep(idle_seconds)
            continue
        # No await from here on, so no connection can be accepted in between. One still in
        # the backlog is cut off, and its proxy starts over.
        listener.close()
        for path in (socket_path, pid_file, socket_path.with_suffix(".log")):
            path.unlink(missing_ok=True)
        lock.close()
        return


def main() -> None:
    asyncio.run(run(sys.argv[1]))


if __name__ == "__main__":
    main()
