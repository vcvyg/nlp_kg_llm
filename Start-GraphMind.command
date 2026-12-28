#!/bin/sh
cd "$(dirname "$0")" || exit 1
python3 -S -m graphmind defense || { echo "Python 3.10+ is required. Press Enter to close."; read -r choice; }
