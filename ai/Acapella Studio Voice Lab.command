#!/bin/sh
# Starts Acapella Studio Voice Lab and opens it in your browser (macOS / Linux). Close this window to quit.
cd "$(dirname "$0")" || exit 1
exec ./.venv/bin/python studio.py
