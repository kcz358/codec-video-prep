"""Exercise installed codec motion and unchanged Aero sparse restoration."""

import argparse
from pathlib import Path

import numpy as np
from codec_video_prep import run_preinfer_memory
from codec_video_prep.cv_reader_fast import read_video_fast_selected, read_video_fast_selected_segment
from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost

parser = argparse.ArgumentParser()
parser.add_argument('media_dir', type=Path)
root = parser.parse_args().media_dir
ids = [97, 100, 105, 120]
for name in ['motion_h264.mp4', 'motion_cavlc.mp4', 'motion_hevc.mp4', 'motion_vp9.webm']:
    video = str(root / name)
    serial = read_video_fast_selected(video, ids, export_motion=1, export_bitcost=1, thread_type='slice')
    segment = read_video_fast_selected_segment(video, ids, seek_frame=90, end_frame=125,
                                              export_motion=1, export_bitcost=1, thread_type='slice')
    assert len(serial) == len(segment) == len(ids)
    for a, b in zip(serial, segment):
        assert a['frame_idx'] == b['frame_idx']
        np.testing.assert_allclose(a['motion'], b['motion'])
        motion = a['motion']
        assert np.isfinite(motion).all() and motion[..., 3].any()
        assert np.abs(motion[..., :2]).max() > 0
        assert np.abs(motion[..., 2]).max() > 0
    parallel = cv_reader_fetch_bitcost(video, ids, export_motion=1, parallel_segments=2,
                                      threads_per_segment=1)
    for a, b in zip(serial, parallel):
        np.testing.assert_allclose(a['motion'], b['motion'])
    result = run_preinfer_memory(video, score_source='bitcost_mv', retain_ratio=0.3,
                                frame_sampling_mode='fps', sample_fps=8, patch=16,
                                images_per_group=2, grouping_mode='fixed', group_size=16)
    assert result.summary['token_budget']['retained_ratio'] == 0.3
    print(name, 'MV, seek, parallel segments and budget OK')
video = str(root / 'motion_h264.mp4')
from aero_realtime.dataset.aero_realtime_stream.iterable import _restore_sparse_frames
for grouping in ['fixed', 'readiness']:
    result = run_preinfer_memory(video, score_source='bitcost_mv', retain_ratio=0.3,
                                frame_sampling_mode='fps', sample_fps=8, patch=16,
                                images_per_group=2, grouping_mode=grouping, group_size=16,
                                start=1.0, end=7.0)
    ids = result.frame_ids.tolist()
    gop_ids = [0] * len(ids)
    for g in result.summary['group_specs']:
        gop_ids[g['start']:g['end']] = [g['group_idx']] * (g['end'] - g['start'])
    restored = _restore_sparse_frames(
        canvases=result.canvases_rgb.transpose(0, 3, 1, 2), src_positions=result.src_patch_positions,
        frame_ids=ids, frame_pts=[i / result.summary['fps'] for i in ids],
        grid_hw=[result.summary['hb_wb']] * len(ids), gop_ids=gop_ids,
        images_per_group=2, patch_size=16, block_size=2)
    assert sum(restored.frame_patch_counts) == result.summary['token_budget']['retained_visual_tokens'] * 4
    print(grouping, 'unchanged Aero restoration OK')
print('Verified', __import__('codec_video_prep').__file__)
