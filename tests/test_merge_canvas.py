from unittest.mock import patch

import numpy as np

from codec_selector.core.config import VideoMetadata
from codec_video_prep import run_preinfer_memory
from codec_video_prep.merge import CodecMergeConfig, CodecMergeResult


def test_canvas_preserves_tiles_centers_padding_and_gops():
    tiles = np.arange(10 * 32 * 32 * 3, dtype=np.uint16).astype(np.uint8).reshape(10, 32, 32, 3)
    regions = np.array([[0, 0, 0, 64, 128]] + [
        [1, y, x, 32, 32] for y in (0, 32) for x in (0, 32, 64, 96)
    ] + [[2, 0, 0, 64, 128]])
    result = CodecMergeResult(tiles, regions, np.array([10, 20, 30]),
        np.array([1., 2., 3.]), np.array([1, 8, 1]), np.array([0, 2, 3]),
        {'output_hw': [64, 128], 'source_fps': 10})

    canvases = result.canvases_rgb
    positions = result.src_patch_positions.reshape(4, 4, 8, 3)
    mapping = result.src_region_indices.reshape(4, 2, 4)
    assert canvases.shape == (4, 64, 128, 3)
    assert mapping[mapping >= 0].tolist() == list(range(10))
    assert result.summary['group_specs'][1]['global_img_offset'] == 2
    assert positions[0, :2, :2].tolist() == [
        [[10, 1, 3], [10, 1, 4]], [[10, 2, 3], [10, 2, 4]]]
    for canvas_id, y, x in np.ndindex(mapping.shape):
        index = mapping[canvas_id, y, x]
        rgb = canvases[canvas_id, y*32:(y+1)*32, x*32:(x+1)*32]
        coordinates = positions[canvas_id, y*2:(y+1)*2, x*2:(x+1)*2]
        if index < 0:
            assert not rgb.any()
            assert (coordinates == -1).all()
        else:
            np.testing.assert_array_equal(rgb, tiles[index])
    assert result.canvases_rgb is canvases
    assert result.tile_patch_regions.tolist() == [[0, 0, 0, 4, 8]] + [
        [1, y, x, 2, 2] for y in (0, 2) for x in (0, 2, 4, 6)
    ] + [[2, 0, 0, 4, 8]]


def test_memory_merge_api_preserves_segment_and_old_result_fields():
    meta = VideoMetadata(video='video.mp4', total_frames=100, fps=10, height=64,
                         width=64, codec_name='h264')
    captured = {}

    def fake_merge(video, config, ids):
        captured.update(config=config, ids=ids)
        return CodecMergeResult(np.zeros((len(ids), 32, 32, 3), np.uint8),
            np.array([[i, 0, 0, 64, 64] for i in range(len(ids))]),
            np.array(ids), np.array(ids)/10, np.ones(len(ids), np.int32),
            np.array([0, len(ids)]), {'output_hw': [64, 64], 'source_fps': 10},
            full_frames_rgb=np.zeros((len(ids), 64, 64, 3), np.uint8) if config.return_full_frames else None)

    with patch('codec_selector.core.probe.probe_video', return_value=meta), \
         patch('codec_video_prep.merge.run_codec_merge_memory', side_effect=fake_merge):
        result = run_preinfer_memory('video.mp4', merge_config=CodecMergeConfig(),
            frame_sampling_mode='fps', sample_fps=2, start=2, end=3, return_full_frames=True)

    assert captured['ids'] == [20, 25]
    assert result.canvases_rgb.shape == (2, 64, 64, 3)
    assert result.src_patch_positions.shape == (32, 3)
    assert result.frame_ids.tolist() == [20, 25]
    assert result.summary['hb_wb'] == [4, 4]
    assert result.regions.shape == (2, 5)
    assert result.src_region_indices[result.src_region_indices >= 0].tolist() == [0, 1]
    assert captured['config'].return_full_frames
    assert result.full_frames_rgb.shape == (2, 64, 64, 3)
    assert result.tiles_rgb.shape == (2, 32, 32, 3)
    assert result.tile_patch_regions.tolist() == [[0, 0, 0, 4, 4], [1, 0, 0, 4, 4]]
