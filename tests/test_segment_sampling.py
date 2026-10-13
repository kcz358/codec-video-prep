from __future__ import annotations

import pytest

from codec_selector.core.config import BitcostReadinessConfig, VideoMetadata
from codec_selector.core.pipeline import _dedup_and_refill_frame_ids, _shift_frame_ids_off_keyframes
from codec_selector.plugins.samplers.basic import sample_frames


@pytest.mark.parametrize("mode", ["uniform_count", "fps", "all_frames"])
def test_segment_sampling_keeps_original_frame_ids(mode):
    meta = VideoMetadata(video="video.mp4", total_frames=100, fps=10, height=32, width=32, codec_name="h264")
    cfg = BitcostReadinessConfig(video="video.mp4", out_dir="", frame_sampling_mode=mode,
                                 num_sampled_frames=5, sample_fps=2, start=2.0, end=3.0)

    frame_ids, debug = sample_frames(meta, cfg)

    assert frame_ids
    assert min(frame_ids) >= 20
    assert max(frame_ids) < 30
    assert debug["start_frame"] == 20
    assert debug["end_frame"] == 30


def test_keyframe_adjustment_stays_in_segment():
    shifted = _shift_frame_ids_off_keyframes([20, 29], [20, 29], 100,
                                             first_frame=20, end_frame=30)
    refilled = _dedup_and_refill_frame_ids(shifted, 100, [20, 29],
                                           first_frame=20, end_frame=30)

    assert len(refilled) == 2
    assert all(20 <= fid < 30 for fid in refilled)


def test_empty_segment_is_rejected():
    meta = VideoMetadata(video="video.mp4", total_frames=100, fps=10, height=32, width=32, codec_name="h264")
    cfg = BitcostReadinessConfig(video="video.mp4", out_dir="", start=10.0)

    with pytest.raises(ValueError, match="selects no video frames"):
        sample_frames(meta, cfg)
