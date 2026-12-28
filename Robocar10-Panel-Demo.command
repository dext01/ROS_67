#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "=== Robocar №10 · Демо-режим пульта (без робота) ==="
echo "Запускаю локальный веб-пульт на порту 8080 (выход: Ctrl+C)"
python3 tools/robocar_panel.py --demo --open --host 127.0.0.1 --port 8080
