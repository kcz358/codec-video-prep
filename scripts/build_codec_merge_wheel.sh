#!/usr/bin/env bash
set -euo pipefail
codec_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
codec_output="${1:-$codec_project_root/wheelhouse}"
codec_python="${CODEC_BUILD_PYTHON:-python}"
export CODEC_FFMPEG_ROOT="${CODEC_FFMPEG_ROOT:-$codec_project_root/build_dependencies/ffmpeg}"
export CODEC_X265_ROOT="${CODEC_X265_ROOT:-$codec_project_root/build_dependencies/x265}"
for codec_dependency in "$CODEC_FFMPEG_ROOT" "$CODEC_X265_ROOT"; do
    if [[ ! -d "$codec_dependency/include" || ! -d "$codec_dependency/lib" ]]; then
        echo "Missing dependency headers/libraries: $codec_dependency" >&2
        exit 1
    fi
done
mkdir -p "$codec_output"
codec_output="$(cd -- "$codec_output" && pwd)"
codec_build_dir="$(mktemp -d -t codec-wheel-XXXXXXXX)"
trap 'rm -rf -- "$codec_build_dir"' EXIT
cd "$codec_project_root"
"$codec_python" setup.py egg_info --egg-base "$codec_build_dir" \
    build --build-base "$codec_build_dir/build" \
    bdist_wheel --bdist-dir "$codec_build_dir/stage" --dist-dir "$codec_build_dir/wheels"
for codec_wheel in "$codec_build_dir"/wheels/*.whl; do
    codec_destination="$codec_output/$(basename -- "$codec_wheel")"
    if [[ -e "$codec_destination" ]]; then
        echo "Wheel already exists: $codec_destination; use a new output directory" >&2
        exit 1
    fi
    cp "$codec_wheel" "$codec_destination"
done
