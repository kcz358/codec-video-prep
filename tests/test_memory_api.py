from __future__ import annotations

import numpy as np

from codec_selector.core.config import PipelineResult
from codec_video_prep import api


def test_run_preinfer_memory_returns_arrays_without_persistence(monkeypatch):
    canvases = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    positions = np.zeros((8, 3), dtype=np.int32)
    frame_ids = np.arange(4, dtype=np.int32)
    captured = {}

    def fake_run(config):
        captured["config"] = config
        return PipelineResult(
            out_dir="",
            meta_path="",
            canvas_files=[],
            summary={"timing_sec": {"total": 1.0}},
            canvases_rgb=canvases,
            src_patch_positions=positions,
            frame_ids=frame_ids,
        )

    monkeypatch.setattr(api, "run_bitcost_readiness", fake_run)
    result = api.run_preinfer_memory("video.mp4", sample_fps=2, start=1.0, end=3.0)

    assert captured["config"].out_dir == ""
    assert captured["config"].persist_outputs is False
    assert captured["config"].save_mask_video is False
    assert captured["config"].start == 1.0
    assert captured["config"].end == 3.0
    assert result.canvases_rgb is canvases
    assert result.src_patch_positions is positions
    assert result.frame_ids is frame_ids
    assert result.timings == {"total": 1.0}


def test_motion_mode_is_explicit_and_env_reaches_existing_calls(monkeypatch):
    captured = {}

    def fake_run(config):
        captured["config"] = config
        return PipelineResult("", "", [], {}, np.zeros((2, 32, 32, 3), np.uint8),
                              np.zeros((8, 3), np.int32), np.arange(4, dtype=np.int32))

    monkeypatch.setattr(api, "run_bitcost_readiness", fake_run)
    monkeypatch.delenv("CODEC_VIDEO_PREP_SCORE_SOURCE", raising=False)
    monkeypatch.delenv("CODEC_VIDEO_PREP_RETAIN_RATIO", raising=False)
    api.run_preinfer_memory("video.mp4")
    assert captured["config"].score_source == "bitcost"
    assert captured["config"].retain_ratio is None
    monkeypatch.setenv("CODEC_VIDEO_PREP_SCORE_SOURCE", "bitcost_mv")
    monkeypatch.setenv("CODEC_VIDEO_PREP_RETAIN_RATIO", "0.3")
    api.run_preinfer_memory("video.mp4")
    assert captured["config"].score_source == "bitcost_mv"
    assert captured["config"].retain_ratio == 0.3
