#!/bin/sh
# macOS / Linux launcher (double-click on a Mac). Make it runnable once with:  chmod +x "Acapella Studio.command"
cd "$(dirname "$0")" || exit 1
exec ./.venv/bin/python main.py "$@"
