"""Stream final x265 metadata and sampled RGB directly into GOP merging."""

from dataclasses import asdict
from fractions import Fraction
from queue import Full, Queue
import pickle
import tempfile
from threading import Event, Thread
import time
from typing import Sequence

import numpy as np


def iter_encoder_gops(video: str, config, frame_ids: Sequence[int] | None = None):
    if config.merge_workers != 1:
        raise ValueError('encoder metadata streaming currently requires merge_workers=1')
    from .merge import _merge_decoded_group

    started = time.perf_counter()
    encoded = _iter_encoded_gops(video, config, frame_ids)
    if config.encoder_merge_prefetch:
        encoded = _prefetch_gops(encoded, config.encoder_merge_prefetch)
    if config.adaptive_gop:
        encoded = _iter_adaptive_groups(encoded, config)
    try:
        for items, source_ids, summary, timings in encoded:
            result = _merge_decoded_group(items, summary['sample_fps'],
                sum(item['packet_size'] * 8 for item in items), config,
                source_ids, summary['source_fps'])
            result.summary.update(summary)
            result.summary['timings'].update(timings)
            result.summary['pipeline_wall_seconds'] = time.perf_counter() - started
            yield result
    finally:
        encoded.close()


def _iter_adaptive_groups(encoded, config):
    from codec_selector.core.pipeline import _build_adaptive_gop_groups

    with tempfile.TemporaryFile() as cache:
        costs = []
        try:
            for items, source_ids, summary, timings in encoded:
                records = [{key: item[key] for key in
                            ('frame_idx', 'pict_type', 'pixels', 'bitcost', 'packet_size')} for item in items]
                costs.extend(float(np.asarray(item['bitcost']['sub_mb_bit_cost'], np.float64).sum()) for item in records)
                pickle.dump((records, source_ids, summary, timings), cache, protocol=pickle.HIGHEST_PROTOCOL)
                del items, records
        finally:
            encoded.close()
        tick = time.perf_counter()
        groups, debug = _build_adaptive_gop_groups(list(range(len(costs))),
            [np.asarray([cost]) for cost in costs], config.min_gop_frames, config.max_gop_frames,
            config.adaptive_gop_gamma, config.adaptive_gop_percentile)
        grouping_seconds = time.perf_counter()-tick
        cache.seek(0)
        records = []
        offset = 0
        for group in groups:
            items = []
            source_ids = []
            timings = {}
            while len(items) < group.frame_count:
                if offset == len(records):
                    records, ids, summary, chunk_timings = pickle.load(cache)
                    offset = 0
                    for name, seconds in chunk_timings.items():
                        timings[name] = timings.get(name, 0.0) + seconds
                count = min(group.frame_count-len(items), len(records)-offset)
                items.extend(records[offset:offset+count])
                source_ids.extend(ids[offset:offset+count])
                offset += count
            if group.group_idx == 0:
                timings['adaptive_grouping'] = grouping_seconds
            yield items, np.asarray(source_ids, np.int64), {
                **summary, 'gop_index': group.group_idx, 'grouping_mode': 'adaptive_bitcost',
                'stop_reason': group.stop_reason, 'adaptive_gop_threshold': debug['threshold'],
                **group.readiness}, timings


def _prefetch_gops(encoded, capacity):
    queue = Queue(maxsize=capacity)
    stopped = Event()
    finished = object()
    errors = []

    def put(value):
        while not stopped.is_set():
            try:
                queue.put(value, timeout=0.1)
                return True
            except Full:
                pass
        return False

    def produce():
        try:
            for value in encoded:
                if not put(value):
                    break
        except BaseException as error:
            errors.append(error)
        finally:
            encoded.close()
            put(finished)

    producer = Thread(target=produce, name='codec-gop-encoder', daemon=True)
    producer.start()
    try:
        while True:
            value = queue.get()
            if value is finished:
                if errors:
                    raise errors[0]
                return
            yield value
    finally:
        stopped.set()
        producer.join()


def _iter_encoded_gops(video: str, config, frame_ids: Sequence[int] | None):
    from . import x265_encoder
    from .cv_reader_fast import read_video_fast_selected_segment
    from codec_selector.codec_patch_gop.utils import smart_resize
    from codec_selector.codec_patch_gop.video_probe import get_total_frames_fps

    total, source_fps, height, width = get_total_frames_fps(video)
    if total < 1 or source_fps <= 0:
        raise ValueError('source video must have a positive frame count and FPS')
    ids = (np.linspace(0, total-1, min(total, config.num_sampled_frames), dtype=np.int64)
           if frame_ids is None else np.asarray(frame_ids, np.int64))
    if ids.ndim != 1 or len(ids) < 1 or ids[0] < 0 or ids[-1] >= total or (np.diff(ids) <= 0).any():
        raise ValueError('frame_ids must be sorted unique indices inside the source video')
    height, width = smart_resize(height, width, factor=32, max_pixels=config.max_pixels)
    fps = float(source_fps*(len(ids)-1)/(ids[-1]-ids[0])) if len(ids) > 1 else source_fps
    rate = Fraction(str(fps)).limit_denominator(1000000)
    fps = float(rate)
    threads = config.encoder_threads or config.thread_count
    encoder = x265_encoder.create(width, height, rate.numerator, rate.denominator,
        preset=config.encoder_preset, threads=threads,
        frame_threads=config.encoder_frame_threads or threads, wpp=int(config.encoder_wpp),
        max_gop=config.max_gop_frames, min_gop=config.min_gop_frames)
    pending_pixels = {}
    gop = []
    index = emitted = 0
    decode_seconds = encode_seconds = 0.0
    peak_frames = 0

    def finish(items):
        nonlocal index, decode_seconds, encode_seconds
        sample_indices = [int(i['frame_idx']) for i in items]
        summary = {'gop_index': index, 'video': str(video), 'output_hw': [height, width],
            'sample_fps': fps, 'source_fps': source_fps, 'config': asdict(config),
            'metadata_source': 'encoder', 'bitcost_measurement': 'final CABAC arithmetic coding bits',
            'payload_measurement': 'actual emitted Annex-B NAL bytes including in-band headers',
            'peak_pending_rgb_frames': peak_frames}
        timings = {'source_decode': decode_seconds,
            'sample_and_encode': encode_seconds + decode_seconds, 'encoder': encode_seconds,
            'encoded_decode': 0.0, 'packet_probe': 0.0}
        decode_seconds = encode_seconds = 0.0
        index += 1
        return items, ids[sample_indices], summary, timings

    def accept(item):
        nonlocal emitted
        if item is None:
            return
        fid = int(item['frame_idx'])
        if fid != emitted or fid not in pending_pixels:
            raise RuntimeError('encoder output must preserve every sampled frame in display order')
        if item.get('bitcost') is None:
            raise RuntimeError('x265 final metadata export is incomplete')
        item['pixels'] = pending_pixels.pop(fid)
        emitted += 1

    for start in range(0, len(ids), config.decode_chunk_frames):
        chunk_ids = ids[start:start+config.decode_chunk_frames].tolist()
        tick = time.perf_counter()
        chunk = read_video_fast_selected_segment(str(video), chunk_ids, chunk_ids[0], chunk_ids[-1],
            export_pixels=1, out_h=height, out_w=width,
            thread_count=config.thread_count, thread_type='frame')
        decode_seconds += time.perf_counter()-tick
        if [int(i['frame_idx']) for i in chunk] != chunk_ids:
            raise RuntimeError('native decoder did not return every sampled source frame')
        for offset, source in enumerate(chunk):
            fid = start + offset
            pending_pixels[fid] = source.pop('pixels')
            peak_frames = max(peak_frames, len(pending_pixels) + len(gop) + len(chunk) - offset - 1)
            tick = time.perf_counter()
            item = x265_encoder.encode(encoder, pending_pixels[fid], fid)
            encode_seconds += time.perf_counter()-tick
            accept(item)
            if item is not None:
                if item['pict_type'] == 'I' and gop:
                    result = finish(gop)
                    gop = [item]
                    yield result
                else:
                    gop.append(item)
    while True:
        tick = time.perf_counter()
        item = x265_encoder.encode(encoder)
        encode_seconds += time.perf_counter()-tick
        if item is None:
            break
        accept(item)
        if item['pict_type'] == 'I' and gop:
            result = finish(gop)
            gop = [item]
            yield result
        else:
            gop.append(item)
    if emitted != len(ids) or pending_pixels:
        raise RuntimeError('encoder failed to emit every sampled frame')
    if gop:
        yield finish(gop)
