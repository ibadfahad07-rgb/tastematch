#!/bin/bash
# Double-click this file to start TasteMatch. Close the Terminal window to stop it.
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "Starting TasteMatch… (first start can take ~30 seconds)"
uv run python app.py
