#!/bin/sh
# Builds the Linux plugins on a Mac, in a Rocky 8 container: tools/linux/build.sh [options of package.py]
# NUKE_FILES is the folder that nuke_files.py wrote. Remove all of it again with: colima delete --data --profile rocky8
set -e
here=$(cd "$(dirname "$0")/../.." && pwd)
files=$(cd "${NUKE_FILES:?has to name the folder that nuke_files.py wrote}" && pwd)
[ -d "$files" ] || { echo "no Nuke files in $files: run tools/linux/nuke_files.py first"; exit 1; }
# Colima 0.10.3 does not see that macOS 27 has Rosetta for Linux built in, and would use the much slower QEMU.
rosetta="$HOME/.colima/_lima/_config/override.yaml"
[ -e "$rosetta" ] || { mkdir -p "$(dirname "$rosetta")"; printf 'vmOpts:\n  vz:\n    rosetta:\n      enabled: true\n      binfmt: true\n' > "$rosetta"; }
colima status --profile rocky8 >/dev/null 2>&1 || colima start --profile rocky8 --vm-type vz --vz-rosetta --binfmt=false --activate=false \
  --cpu 8 --memory 12 --disk 20 --mount "$here:w" --mount "$files"
docker="docker --context colima-rocky8"
$docker build --platform linux/amd64 -t openbokeh-rocky8 "$here/tools/linux"
$docker run --rm --platform linux/amd64 -v "$here:/openBokeh" -v "$files:/nuke:ro" -v openbokeh-target:/target \
  -v openbokeh-crates:/opt/cargo/registry -e CARGO_TARGET_DIR=/target -e CARGO_BUILD_JOBS -e HOME=/home/builder openbokeh-rocky8 \
  sh -c 'mkdir -p "$HOME"; exec python3.12 tools/package.py --nuke /nuke/Nuke* "$@"' package "$@"
