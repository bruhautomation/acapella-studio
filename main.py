"""Launch Acapella Studio."""
import multiprocessing
import sys

#: In a packaged Acapella Studio there is no separate python, so the assistant's MCP server (see
#: acapella/core/claude_code.py) is this executable started with this flag.
MCP_FLAG = "--claude-code-mcp"

#: Reading sheet music runs in a process of its own, for the same reason (acapella/core/from_recording.py).
SHEET_FLAG = "--sheet-reader"


def read_sheet_music(args: list[str]) -> int:
    """ai/core/omr.py, which ships with the app: it needs none of the AI engine."""
    import os
    import tempfile
    from pathlib import Path

    # never into the app itself: a Mac app that changes stops matching its signature
    os.environ.setdefault("ACAPELLA_AI_DATA", str(Path(tempfile.gettempdir()) / "acapella-sheet-reader"))
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "ai"))
    from core.omr import main as omr_main

    return omr_main(args)


if __name__ == "__main__":
    # A packaged app starts its analysis workers (acapella/dsp/offload.py) by running itself
    # again; this turns those runs into workers instead of more windows.
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == MCP_FLAG:
        from acapella.core.claude_code_mcp import main as mcp_main

        raise SystemExit(mcp_main())
    if len(sys.argv) > 1 and sys.argv[1] == SHEET_FLAG:
        raise SystemExit(read_sheet_music(sys.argv[2:]))
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        # The packaged Python looks for the web's certificates where they were on the Mac that built it.
        import os

        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    from acapella.ui.app import main

    raise SystemExit(main())
