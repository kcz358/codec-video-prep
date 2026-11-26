import numpy as np
import cv2
import pytest
from threading import Event
import threading

from codec_video_prep import CodecMergeConfig, iter_codec_merge, run_preinfer_memory, x265_encoder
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


@pytest.mark.parametrize('options', [{}, {'adaptive_gop_gamma': 1e10}, {'adaptive_gop': False},
                                    {'metadata_source': 'decoder'},
                                    {'metadata_source': 'decoder', 'merge_workers': 2}])
def test_memory_merge_uses_encoded_bitcost_and_protects_group_starts(tmp_path, monkeypatch, options):
    from codec_selector.core.pipeline import _build_adaptive_gop_groups

    rng = np.random.default_rng(42)
    first, second = rng.integers(0, 256, (2, 96, 96, 3), dtype=np.uint8)
    video = str(tmp_path / 'cut.avi')
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*'FFV1'), 10, (96, 96))
    assert writer.isOpened()
    for index in range(200):
        writer.write(first if index < 80 else second)
    writer.release()
    costs = []
    creates = []
    packet_bits = []
    create, encode = x265_encoder.create, x265_encoder.encode

    def capture_create(*args, **kwargs):
        creates.append(kwargs)
        return create(*args, **kwargs)

    def capture_encode(*args, **kwargs):
        item = encode(*args, **kwargs)
        if item is not None:
            costs.append(float(np.asarray(item['bitcost']['sub_mb_bit_cost'], np.float64).sum()))
            packet_bits.append(item['packet_size']*8)
        return item

    monkeypatch.setattr(x265_encoder, 'create', capture_create)
    monkeypatch.setattr(x265_encoder, 'encode', capture_encode)
    if options.get('metadata_source') == 'decoder':
        from codec_video_prep import cv_reader_fast
        read = cv_reader_fast.read_video_fast_selected_segment

        def capture_read(*args, **kwargs):
            items = read(*args, **kwargs)
            if kwargs.get('export_bitcost'):
                costs.extend(float(np.asarray(item['bitcost']['sub_mb_bit_cost'], np.float64).sum()) for item in items)
            return items

        monkeypatch.setattr(cv_reader_fast, 'read_video_fast_selected_segment', capture_read)
    config = CodecMergeConfig(max_pixels=9216, encoder_preset='fast',
        encoder_threads=4, encoder_frame_threads=4, encoder_wpp=True,
        encoder_merge_prefetch=1, **options)
    result = run_preinfer_memory(video, merge_config=config, frame_sampling_mode='fps', sample_fps=5)
    assert len(creates) == (0 if config.metadata_source == 'decoder' else 1)
    assert result.frame_ids.tolist() == list(range(0, 200, 2))
    ranges = [(group['start'], group['end']) for group in result.summary['group_specs']]
    if config.adaptive_gop:
        groups, debug = _build_adaptive_gop_groups(list(range(100)),
            [np.asarray([cost]) for cost in costs], 8, 64,
            config.adaptive_gop_gamma, config.adaptive_gop_percentile)
        if config.merge_workers == 1:
            assert ranges == [(group.start, group.end) for group in groups]
            assert result.summary['gops'][0]['adaptive_gop_threshold'] == debug['threshold']
        if not config.adaptive_gop_gamma:
            cut = next(group for group in result.summary['gops'] if group['first_sample_frame'] == 40)
            assert cut['picture_types'][0] == 'P'
            if config.merge_workers == 1:
                assert costs[40] > 1000 * costs[39]
    else:
        assert ranges == [(0, 64), (64, 100)]
    for start, _ in ranges:
        regions = result.regions[result.regions[:, 0] == start]
        assert len(regions) == 9
        assert (regions[:, 3:] == 32).all()
    if config.metadata_source == 'encoder':
        for (start, end), group in zip(ranges, result.summary['gops']):
            assert group['payload_bits'] == sum(packet_bits[start:end])
    assert result.summary['compression_ceiling_verified']
    assert (result.src_patch_positions[:, 0][result.src_patch_positions[:, 0] >= 0] % 2 == 0).all()
    assert not any(t.name == 'codec-gop-encoder' for t in threading.enumerate())
