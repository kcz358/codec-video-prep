import numpy as np

from codec_video_prep.merge import merge_decoded_gop


def test_gop_tiles_source_positions_and_codec_ceiling():
    coding = np.empty((8, 8, 5), np.int32)
    coding[:] = (0, 0, 64, 64, 1)
    pixels = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    first = {'frame_idx': 0, 'pict_type': 'I', 'height': 64, 'width': 64,
             'pixels': pixels, 'coding_units': coding,
             'bitcost': {'sub_mb_bit_cost': np.ones((16, 16))}}
    second = {**first, 'frame_idx': 1, 'pict_type': 'P'}
    result = merge_decoded_gop([first, second], 30, 2*24576,
                               source_frame_ids=[15, 45], source_fps=30)
    assert result.tiles_rgb.shape == (5, 32, 32, 3)
    assert result.regions.tolist() == [[0, 0, 0, 32, 32], [0, 0, 32, 32, 32],
                                     [0, 32, 0, 32, 32], [0, 32, 32, 32, 32],
                                     [1, 0, 0, 64, 64]]
    for tile, (_, y, x, h, w) in zip(result.tiles_rgb[:4], result.regions[:4]):
        np.testing.assert_array_equal(tile, pixels[y:y+h, x:x+w, ::-1])
    assert result.frame_ids.tolist() == [15, 45]
    assert result.frame_timestamps.tolist() == [.5, 1.5]
    assert result.frame_tile_offsets.tolist() == [0, 4, 5]
    assert result.summary['compression_ceiling_verified']


def test_single_i_frame_keeps_all_pixels():
    pixels = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    item = {'frame_idx': 16, 'pict_type': 'I', 'height': 64, 'width': 64,
            'pixels': pixels, 'bitcost': {'sub_mb_bit_cost': np.ones((16, 16))}}
    result = merge_decoded_gop([item], 30, 24576)
    assert result.frame_region_counts.tolist() == [4]
    assert not result.summary['target_reached']
    for tile, (frame, y, x, h, w) in zip(result.tiles_rgb, result.regions):
        assert frame == 16 and h == w == 32
        np.testing.assert_array_equal(tile, pixels[y:y+h, x:x+w, ::-1])
