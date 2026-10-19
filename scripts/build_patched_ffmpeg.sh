#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INSTALL="${CODEC_FFMPEG_ROOT:-$ROOT/build_dependencies/ffmpeg_full_skip}"
if [[ -d "$INSTALL/include" && -d "$INSTALL/lib" ]]; then
    echo "Reusing patched FFmpeg: $INSTALL"
    exit 0
fi
if [[ -e "$INSTALL" ]]; then
    echo "Incomplete FFmpeg installation: $INSTALL; use a new CODEC_FFMPEG_ROOT" >&2
    exit 1
fi
BUILD="$(mktemp -d -t codec-ffmpeg-XXXXXXXX)"
trap 'rm -rf -- "$BUILD"' EXIT

tar xf "$ROOT/ffmpeg/ffmpeg-snapshot.tar.bz2" -C "$BUILD" --strip-components=1

export FFMPEG_PATCH_DIR="$ROOT/ffmpeg_patch/full_skip"
export FFMPEG_INSTALL_DIR="$BUILD"
bash "$FFMPEG_PATCH_DIR/patch.sh"

cd "$BUILD"
./configure \
  --prefix="$INSTALL" \
  --enable-shared \
  --disable-static \
  --disable-programs \
  --disable-doc \
  --disable-debug \
  --disable-x86asm \
  --enable-avcodec \
  --enable-avformat \
  --enable-avutil \
  --enable-swresample \
  --enable-swscale \
  --enable-protocol=file \
  --enable-demuxer=mov \
  --enable-demuxer=matroska \
  --enable-demuxer=h264 \
  --enable-demuxer=hevc \
  --enable-parser=h264 \
  --enable-parser=hevc \
  --enable-decoder=h264 \
  --enable-decoder=hevc

NPROC="${CODEC_BUILD_JOBS:-8}"
make -j"$NPROC"
make install
