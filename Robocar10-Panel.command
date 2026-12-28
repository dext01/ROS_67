#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PORT=8080
echo "=== Robocar №10 · Подключение пульта запуска ==="
echo "Выберите способ подключения к Orange Pi (robocar-10):"
echo "  1) Wi-Fi AutoRace_2026 (10.2.9.77)"
echo "  2) Ethernet напрямую (10.77.67.238)"
echo "  3) NetBird (100.107.234.88)"
echo "  4) mDNS (robocar-10.local)"
echo "  5) Ввести свой IP вручную"
read -r -p "Номер [1]: " choice
case "${choice:-1}" in
    1) HOST="10.2.9.77" ;;
    2) HOST="10.77.67.238" ;;
    3) HOST="100.107.234.88" ;;
    4) HOST="robocar-10.local" ;;
    5) read -r -p "IP или хост Orange Pi: " HOST ;;
    *) HOST="10.2.9.77" ;;
esac

echo "Подключаюсь к orangepi@$HOST и пробрасываю локальный порт $PORT..."
(sleep 2 && python3 -c "import webbrowser; webbrowser.open('http' + '://127.0.0.1:$PORT')") &
ssh -t -o ExitOnForwardFailure=yes -o ServerAliveInterval=3 -o ServerAliveCountMax=2 \
    -L "127.0.0.1:${PORT}:127.0.0.1:${PORT}" "orangepi@$HOST" \
    'bash -lc "set -e; cd ~/robocar10-releases/current; source /opt/ros/lyrical/setup.bash; source ~/ardu_ws/install/setup.bash; source install/setup.bash; export ROS_DOMAIN_ID=13 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST; exec python3 tools/robocar_panel.py --host 127.0.0.1 --port 8080 --domain-id 13"'
