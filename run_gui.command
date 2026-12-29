#!/bin/bash
# Double-click (macOS) or run in a terminal to start CV Studio.
cd "$(dirname "$0")" && exec ../.venv/bin/python gui.py "$@"
