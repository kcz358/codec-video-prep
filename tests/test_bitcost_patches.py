import numpy as np

from codec_video_prep.bitcost_patches import allocate_bitcost_patches


def test_gop_budget_prefers_lower_bits_across_frames():
    boxes = np.asarray([(0, x, 32, 32) for x in range(0, 128, 32)], np.int32)
    low = np.ones((8, 32), np.float64); high = np.full((8, 32), 100.0)
    result = allocate_bitcost_patches([boxes, boxes], [high, low], 6*24576)
    assert result.summary['final_tokens'] == 6
    assert len(result.regions[0]) == 4 and len(result.regions[1]) == 2
    assert result.summary['compression_ceiling_verified']
    for regions in result.regions:
        coverage = np.zeros((32, 128), np.uint8)
        for y, x, h, w in regions: coverage[y:y+h, x:x+w] += 1
        assert (coverage == 1).all()


def test_integer_codec_ceiling_and_preserved_old_regions():
    boxes = np.asarray([(0, 0, 64, 64), (0, 64, 32, 32), (32, 64, 32, 32)], np.int32)
    result = allocate_bitcost_patches([boxes], [np.ones((16, 24))], 24577)
    assert result.summary['target_tokens'] == 2 and result.summary['final_tokens'] == 2
    assert [0, 0, 64, 64] in result.regions[0].tolist()


def test_geometry_limit_reports_unreached_target():
    boxes = np.asarray([(0, 0, 32, 32), (0, 32, 32, 32)], np.int32)
    result = allocate_bitcost_patches([boxes], [np.ones((8, 16))], 24576, max_region_size=32)
    assert result.summary['final_tokens'] == 2
    assert not result.summary['target_reached']


def test_protected_frame_stays_dense_even_with_lower_bitcost():
    boxes = np.asarray([(0, x, 32, 32) for x in range(0, 128, 32)], np.int32)
    low = np.ones((8, 32)); high = np.full((8, 32), 100.0)
    result = allocate_bitcost_patches([boxes, boxes], [low, high], 2*24576,
                                      protected_frames=[0])
    np.testing.assert_array_equal(result.regions[0], boxes)
    assert not result.extra_merged[0].any()
    assert result.regions[1].tolist() == [[0, 0, 32, 128]]
    assert result.summary['final_tokens'] == 5
    assert not result.summary['target_reached']
    assert result.summary['compression_ceiling_verified']
