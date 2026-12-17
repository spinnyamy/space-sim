#!/bin/sh
set -eu

if [ ! -x ".venv/bin/python" ]; then
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r dependancies.txt" >&2
  exit 1
fi

.venv/bin/pyinstaller --noconfirm --clean --onefile --name orbital-sim \
  --add-data "orbital-data-yaml:orbital-data-yaml" main.py
