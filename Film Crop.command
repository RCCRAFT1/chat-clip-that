#!/bin/zsh
# Double-click to open the Film Crop window.
cd "$(dirname "$0")"
exec .venv/bin/python film_crop_gui.py
