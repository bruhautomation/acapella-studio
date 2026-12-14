"""Launch Acapella Studio."""
import multiprocessing
import sys

#: In a packaged Acapella Studio there is no separate python, so the assistant's MCP server (see
#: acapella/core/claude_code.py) is this executable started with this flag.
MCP_FLAG = "--claude-code-mcp"

if __name__ == "__main__":
    # A packaged app starts its analysis workers (acapella/dsp/offload.py) by running itself
    # again; this turns those runs into workers instead of more windows.
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == MCP_FLAG:
        from acapella.core.claude_code_mcp import main as mcp_main

        raise SystemExit(mcp_main())
    from acapella.ui.app import main

    raise SystemExit(main())
