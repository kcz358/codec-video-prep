#!/usr/bin/env bash
set -euo pipefail
codec_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
codec_image="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux2014_x86_64:latest}"
codec_python_tag="${PY_TAG:-cp310-cp310}"
codec_ffmpeg_script="${FFMPEG_BUILD_SCRIPT:-build_pixel_ffmpeg.sh}"
docker run --rm \
  -e "PY_TAG=$codec_python_tag" \
  -e "FFMPEG_BUILD_SCRIPT=$codec_ffmpeg_script" \
  -e "PIP_INDEX_URL=${PIP_INDEX_URL:-}" \
  -e "PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-}" \
  -v "$codec_project_root:/io" "$codec_image" bash -lc '
    set -euo pipefail
    cd /io
    export CODEC_BUILD_PYTHON="/opt/python/$PY_TAG/bin/python"
    export CODEC_FFMPEG_ROOT="/io/build_dependencies/manylinux-$(uname -m)/ffmpeg"
    export CODEC_X265_ROOT="/io/build_dependencies/manylinux-$(uname -m)/x265"
    "$CODEC_BUILD_PYTHON" -m pip install -U pip setuptools wheel numpy cmake
    bash "$FFMPEG_BUILD_SCRIPT"
    bash scripts/build_export_x265.sh
    codec_stage="$(mktemp -d -t codec-manylinux-XXXXXXXX)"
    trap '\''rm -rf -- "$codec_stage"'\'' EXIT
    bash scripts/build_codec_merge_wheel.sh "$codec_stage/raw"
    LD_LIBRARY_PATH="$CODEC_FFMPEG_ROOT/lib:$CODEC_X265_ROOT/lib" \
      auditwheel repair -w "$codec_stage/repaired" "$codec_stage"/raw/*.whl
    mkdir -p wheelhouse
    for codec_wheel in "$codec_stage"/repaired/*.whl; do
      codec_destination="wheelhouse/$(basename -- "$codec_wheel")"
      if [[ -e "$codec_destination" ]]; then
        echo "Wheel already exists: $codec_destination" >&2
        exit 1
      fi
      cp "$codec_wheel" "$codec_destination"
      auditwheel show "$codec_destination"
    done
  '
