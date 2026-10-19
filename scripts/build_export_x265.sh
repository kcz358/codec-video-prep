#!/usr/bin/env bash
set -euo pipefail
codec_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
codec_install="${1:-${CODEC_X265_ROOT:-$codec_project_root/build_dependencies/x265}}"
codec_python="${CODEC_BUILD_PYTHON:-python}"
if [[ -d "$codec_install/include" && -d "$codec_install/lib" ]]; then
    echo "Reusing patched x265: $codec_install"
    exit 0
fi
if [[ -e "$codec_install" ]]; then
    echo "Incomplete x265 installation: $codec_install; use a new installation path" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$codec_install")"
codec_install="$(cd -- "$(dirname -- "$codec_install")" && pwd)/$(basename -- "$codec_install")"
codec_build_root="$(mktemp -d -t codec-x265-XXXXXXXX)"
trap 'rm -rf -- "$codec_build_root"' EXIT
git clone --depth 1 --branch 3.5 https://bitbucket.org/multicoreware/x265_git.git "$codec_build_root/source"
"$codec_python" "$codec_project_root/x265_patch/apply_export.py" "$codec_build_root/source"
cmake -S "$codec_build_root/source/source" -B "$codec_build_root/build" \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_SHARED=ON -DENABLE_CLI=OFF -DENABLE_LIBNUMA=OFF \
    -DENABLE_HDR10_PLUS=OFF -DCMAKE_INSTALL_PREFIX="$codec_install"
cmake --build "$codec_build_root/build" -j "${CODEC_BUILD_JOBS:-8}"
cmake --install "$codec_build_root/build"
echo "Patched x265 installed: $codec_install"
