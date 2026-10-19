"""setuptools configuration for codec-video-prep.

This file handles the C++ extension build and FFmpeg library bundling.
PEP 517 metadata is defined in pyproject.toml.
"""

import os
import shutil
from pathlib import Path

import numpy
from setuptools import Extension, find_packages, setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).parent
ffmpeg_root = Path(os.environ.get("CODEC_FFMPEG_ROOT", ROOT / "build_dependencies" / "ffmpeg"))

extra_link_args = [
    f"-L{ffmpeg_root / 'lib'}",
    "-Wl,--no-as-needed",
    "-lavformat",
    "-lavcodec",
    "-lswscale",
    "-lavutil",
    "-Wl,--as-needed",
    "-Wl,--disable-new-dtags",
    "-Wl,-rpath,$ORIGIN/libs",
    "-Wl,-Bsymbolic",
]

class BuildPyWithFFmpeg(build_py):
    def run(self):
        super().run()
        if x265_root:
            destination = Path(self.build_lib) / "codec_video_prep" / "libs"
            destination.mkdir(parents=True, exist_ok=True)
            for library in (Path(x265_root)/"lib").glob("libx265.so*"):
                shutil.copy2(library, destination/library.name)
        if (ffmpeg_root / "lib").is_dir():
            destination = Path(self.build_lib) / "codec_video_prep" / "libs"
            destination.mkdir(parents=True, exist_ok=True)
            for name in ("avcodec", "avformat", "avutil", "swscale", "swresample"):
                for library in (ffmpeg_root / "lib").glob(f"lib{name}.so*"):
                    shutil.copy2(library, destination / library.name)


ext = Extension(
    "codec_video_prep.cv_reader_fast",
    sources=["native/cv_reader_fast.cpp"],
    include_dirs=[
        str(ffmpeg_root / "include"),
        numpy.get_include(),
    ],
    library_dirs=[],
    libraries=[],
    language="c++",
    extra_compile_args=["-std=c++11", "-O3"],
    extra_link_args=extra_link_args,
)

extensions = [ext]
x265_default = ROOT / "build_dependencies" / "x265"
x265_root = os.environ.get("CODEC_X265_ROOT", str(x265_default) if x265_default.exists() else None)
if x265_root:
    extensions.append(Extension(
        "codec_video_prep.x265_encoder", sources=["native/x265_encoder.cpp"],
        include_dirs=[str(Path(x265_root)/"include"), numpy.get_include(), str(ROOT/"x265_patch")],
        language="c++", extra_compile_args=["-std=c++11", "-O3"],
        extra_link_args=[f"-L{Path(x265_root)/'lib'}", "-lx265", "-Wl,--disable-new-dtags",
                         "-Wl,-rpath,$ORIGIN/libs", "-Wl,-Bsymbolic"],
    ))

# Packages from src/ (codec_video_prep, compressed_video_preinfer)
src_packages = find_packages("src")

# codec_selector is still part of the runtime pipeline used by codec_video_prep.api.
root_packages = find_packages(".", include=["codec_selector", "codec_selector.*"])

packages = src_packages + root_packages

package_dir = {
    "codec_video_prep": "src/codec_video_prep",
    "compressed_video_preinfer": "src/compressed_video_preinfer",
}

setup(
    name="codec-video-prep",
    version="0.2.9",
    description="Codec-aware video preprocessing for training and inference",
    python_requires=">=3.10",
    install_requires=[
        "numpy>=2.0",
        "opencv-python>=4.12",
        "Pillow",
    ],
    entry_points={
        "console_scripts": [
            "codec-video-prep=codec_video_prep.cli:main",
            "codec-video-prep-doctor=codec_video_prep.doctor:main",
            "cv-preinfer=compressed_video_preinfer.cli:main",
            "cv-preinfer-doctor=compressed_video_preinfer.doctor:main",
        ],
    },
    packages=packages,
    package_dir=package_dir,
    package_data={
        "codec_video_prep": ["libs/*.so*"],
        "codec_selector": [],
    },
    ext_modules=extensions,
    cmdclass={"build_py": BuildPyWithFFmpeg},
    zip_safe=False,
)
