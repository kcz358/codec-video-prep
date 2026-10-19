#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
INSTALL="${CODEC_FFMPEG_ROOT:-$ROOT/build_dependencies/ffmpeg}"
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
PATCHDIR="$ROOT/ffmpeg_patch/bitcost_only"


tar xf "$ROOT/ffmpeg/ffmpeg-snapshot.tar.bz2" -C "$BUILD" --strip-components=1

cd "$BUILD"

# Copy pure-additive bitcost collectors (no reconstruction skipping)
cp "$PATCHDIR"/h264_cavlc.c libavcodec/
cp "$PATCHDIR"/h264_cabac.c libavcodec/
cp "$PATCHDIR"/hevcdec.c libavcodec/
cp "$PATCHDIR"/hevcdec.h libavcodec/
cp "$PATCHDIR"/hevc_refs.c libavcodec/
cp "$PATCHDIR"/vp9.c libavcodec/
cp "$PATCHDIR"/vp9shared.h libavcodec/
cp "$PATCHDIR"/vp9dec.h libavcodec/
cp "$PATCHDIR"/codec_motion.h libavcodec/

# Apply header/struct patch for bitcost_buf (H.264 only; HEVC structs are in hevcdec.h)
patch -p1 < "$PATCHDIR/h264_bitcost_only.patch"
patch -p1 < "$PATCHDIR/motion_export.patch"
patch -p1 < "$PATCHDIR/gcc13_mathops.patch"

./configure   --prefix="$INSTALL"   --enable-shared   --disable-static   --disable-programs   --disable-doc   --disable-debug   --enable-avcodec   --enable-avformat   --enable-avutil   --enable-swresample   --enable-swscale   --enable-protocol=file   --enable-demuxer=mov   --enable-demuxer=matroska   --enable-demuxer=h264   --enable-demuxer=hevc   --enable-parser=h264   --enable-parser=hevc   --enable-decoder=h264   --enable-decoder=hevc   --enable-decoder=vp9

NPROC="${CODEC_BUILD_JOBS:-8}"
make -j"$NPROC"
make install

echo "Pixel-capable FFmpeg build complete: $INSTALL"
