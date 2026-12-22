"""The `akasha` command. `akasha serve` is settled here, before the CLI is imported: it runs
once per agent session, and the CLI brings most of the package with it."""
import os
import sys


def _record_fallback(reason: str) -> None:
    """Leave it where `doctor` looks; an MCP client hides its servers' stderr."""
    try:
        from akasha.config import load_config
        from akasha.db import connect
        from akasha.events import emit

        emit(connect(load_config().db_path), "serve.fallback", reason=reason)
    except Exception as exc:                                    # noqa: BLE001
        print(f"akasha: could not record that for doctor: {exc}", file=sys.stderr)


def main() -> int:
    if sys.argv[1:] != ["serve"]:
        from akasha.cli import main as cli

        return cli()

    try:
        os.getcwd()
    except FileNotFoundError:
        # A removed worktree. The root belongs to no checkout, which a home directory can.
        print("akasha: the working directory no longer exists; no repo is assumed",
              file=sys.stderr)
        os.chdir("/")

    from akasha import proxy

    reason = proxy.run()
    if reason is not None:
        print(f"akasha: no shared server ({reason}); this session gets its own",
              file=sys.stderr)
        _record_fallback(reason)
        from akasha.mcp_server import serve

        serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
