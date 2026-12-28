#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
host=${1:-10.2.9.77}
[[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]] || exit 2
shasum -a 256 -c SHA256SUMS
dest="orangepi@$host"
remote=$(ssh "$dest" 'set -e; mkdir -p "$HOME/robocar10-releases"; mktemp -d "$HOME/robocar10-releases/build.XXXXXXXX"')
[[ "$remote" =~ ^/home/orangepi/robocar10-releases/build\.[a-zA-Z0-9]+$ ]] || exit 1
files=$(mktemp)
trap 'rm -f "$files"' EXIT
printf 'SHA256SUMS\n' > "$files"
cut -c67- SHA256SUMS >> "$files"
COPYFILE_DISABLE=1 tar -cf - -T "$files" |
    ssh "$dest" "cd '$remote' && tar -xf -"
ssh "$dest" "cd '$remote' && sha256sum --check SHA256SUMS && bash tools/build_robot.sh"
printf 'Сборка проверена. Каталог %s\n' "$remote"
