import numpy as np
import pytest
from threading import Event
import threading

from codec_video_prep import CodecMergeConfig, iter_codec_merge, x265_encoder
from codec_video_prep.encoder_merge import _prefetch_gops


def test_prefetch_preserves_order_and_propagates_encoder_error():
    def encoded():
        yield 0
        yield 1
        raise ValueError('encoder failed')

    results = _prefetch_gops(encoded(), 1)
    assert next(results) == 0
    assert next(results) == 1
    with pytest.raises(ValueError, match='encoder failed'):
        next(results)


def test_prefetch_closes_encoder_when_consumer_stops():
    closed = Event()

    def encoded():
        try:
            yield from range(100)
        finally:
            closed.set()

    results = _prefetch_gops(encoded(), 1)
    assert next(results) == 0
    results.close()
    assert closed.is_set()


def test_encoder_gop_prefetch_stops_after_early_iterator_close():
    from unittest.mock import patch
    from codec_video_prep.encoder_merge import _iter_encoded_gops

    closed = Event()

    def encoded(*args):
        try:
            yield from _iter_encoded_gops(*args)
        finally:
            closed.set()

    frames = np.zeros((48, 64, 64, 3), np.uint8)

    def decode(video, ids, *args, **kwargs):
        return [{'frame_idx': index, 'pixels': frames[index]} for index in ids]

    config = CodecMergeConfig(max_pixels=4096, max_gop_frames=8, min_gop_frames=4,
        encoder_preset='fast', encoder_merge_prefetch=1)
    with patch('codec_selector.codec_patch_gop.video_probe.get_total_frames_fps',
               return_value=(len(frames), 30., 64, 64)), \
         patch('codec_video_prep.cv_reader_fast.read_video_fast_selected_segment', side_effect=decode), \
         patch('codec_video_prep.encoder_merge._iter_encoded_gops', side_effect=encoded):
        results = iter_codec_merge('synthetic.mp4', config, list(range(len(frames))))
        next(results)
        results.close()
    assert closed.is_set()
    assert not any(t.name == 'codec-gop-encoder' for t in threading.enumerate())


def test_export_preserves_bitstream_and_covers_pixels():
    rng = np.random.default_rng(4)
    frames = rng.integers(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    outputs = []
    for enabled in (0, 1):
        encoder = x265_encoder.create(64, 64, 30, 1, preset='fast', threads=1,
                                      export_metadata=enabled)
        items = []
        for index, frame in enumerate(frames):
            item = x265_encoder.encode(encoder, frame, index, export_nal=1)
            if item:
                items.append(item)
        while (item := x265_encoder.encode(encoder, export_nal=1)) is not None:
            items.append(item)
        outputs.append(items)
    assert b''.join(i['nal'] for i in outputs[0]) == b''.join(i['nal'] for i in outputs[1])
    assert [i['frame_idx'] for i in outputs[1]] == list(range(len(frames)))
    assert outputs[1][0]['pict_type'] == 'I'
    assert all(i['pict_type'] in {'I', 'P'} for i in outputs[1])
    for item in outputs[1]:
        assert (item['coding_units'][..., :4] >= 0).all()
        costs = item['bitcost']
        assert np.isfinite(costs['sub_mb_bit_cost']).all()
        assert (costs['sub_mb_bit_cost'] >= 0).all()
        assert np.isclose(costs['sub_mb_bit_cost'].sum(), costs['ctu_bit_cost'].sum(), rtol=1e-6)
        assert costs['ctu_bit_cost'].sum() <= item['packet_size'] * 8
