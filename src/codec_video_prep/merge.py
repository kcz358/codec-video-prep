"""Full-coverage pixel merging for sampled, re-encoded video."""

from dataclasses import asdict, dataclass
from functools import cached_property
from fractions import Fraction
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Iterator, Sequence

import cv2
import numpy as np

from .bitcost_patches import allocate_bitcost_patches


@dataclass(frozen=True)
class CodecMergeConfig:
    num_sampled_frames: int = 1024
    max_pixels: int = 360448
    max_gop_frames: int = 64
    min_gop_frames: int = 8
    encoder_preset: str = 'medium'
    thread_count: int = 1
    encoder_threads: int | None = None
    encoder_frame_threads: int | None = None
    encoder_wpp: bool = False
    decode_chunk_frames: int = 256
    merge_workers: int = 1
    encoder_merge_prefetch: int = 0
    metadata_source: str = 'encoder'
    images_per_group: int = 2
    return_full_frames: bool = False
    max_region_size: int = 256
    adaptive_gop: bool = True
    adaptive_gop_gamma: float = 0.0
    adaptive_gop_percentile: float = 75.0

    def __post_init__(self):
        if min(self.num_sampled_frames, self.max_pixels, self.max_gop_frames,
               self.min_gop_frames, self.thread_count, self.decode_chunk_frames,
               self.merge_workers, self.images_per_group) < 1:
            raise ValueError('frame counts, pixel limit and thread count must be positive')
        if self.min_gop_frames > self.max_gop_frames:
            raise ValueError('min_gop_frames must not exceed max_gop_frames')
        if self.encoder_merge_prefetch < 0:
            raise ValueError('encoder_merge_prefetch must be nonnegative')
        if any(v is not None and v < 1 for v in (self.encoder_threads, self.encoder_frame_threads)):
            raise ValueError('encoder thread counts must be positive')
        if self.encoder_preset not in {'ultrafast', 'superfast', 'veryfast', 'faster',
                                       'fast', 'medium', 'slow', 'slower', 'veryslow'}:
            raise ValueError('unsupported x265 preset')
        if self.metadata_source not in {'encoder', 'decoder'}:
            raise ValueError('metadata_source must be encoder or decoder')
        if self.max_region_size < 32 or self.max_region_size % 32:
            raise ValueError('max_region_size must be a positive multiple of32')
        if not math.isfinite(self.adaptive_gop_gamma) or self.adaptive_gop_gamma < 0:
            raise ValueError('adaptive_gop_gamma must be finite and nonnegative')
        if not math.isfinite(self.adaptive_gop_percentile) or not 0 <= self.adaptive_gop_percentile <= 100:
            raise ValueError('adaptive_gop_percentile must be between0 and100')


@dataclass
class CodecMergeResult:
    tiles_rgb: np.ndarray
    regions: np.ndarray
    frame_ids: np.ndarray
    frame_timestamps: np.ndarray
    frame_region_counts: np.ndarray
    gop_frame_offsets: np.ndarray
    summary: dict
    images_per_group: int = 2
    full_frames_rgb: np.ndarray | None = None

    def __post_init__(self):
        height, width = self.summary['output_hw']
        capacity = (height // 32) * (width // 32)
        groups = []
        canvas_offset = 0
        offsets = self.frame_tile_offsets
        for index, (start, end) in enumerate(zip(self.gop_frame_offsets[:-1], self.gop_frame_offsets[1:])):
            count = int(offsets[end] - offsets[start])
            canvases = math.ceil(count / (capacity * self.images_per_group)) * self.images_per_group
            groups.append({'group_idx': index, 'start': int(start), 'end': int(end),
                           'global_img_offset': canvas_offset, 'num_canvases': canvases})
            canvas_offset += canvases
        self.summary.update({'hb_wb': [height // 16, width // 16], 'padded_hw': [height, width],
            'patch': 16, 'block_size': 2, 'images_per_group': self.images_per_group,
            'sampled_frames': len(self.frame_ids), 'group_specs': groups,
            'fps': self.summary['source_fps'],
            'src_patch_position_semantics': 'source_frame_id,patch_h,patch_w; center-anchored 2x2 tiles',
            'src_region_indices_semantics': 'region index per raster-ordered 32x32 canvas slot; -1 is padding'})

    @cached_property
    def _canvas_arrays(self):
        started = time.perf_counter()
        height, width = self.summary['output_hw']
        rows, cols = height // 32, width // 32
        groups = self.summary['group_specs']
        count = sum(group['num_canvases'] for group in groups)
        tiles = np.zeros((count * rows * cols, 32, 32, 3), np.uint8)
        positions = np.full((count * rows * cols, 2, 2, 3), -1, np.int32)
        region_indices = np.full(count * rows * cols, -1, np.int64)
        offsets = self.frame_tile_offsets
        source_ids = np.repeat(self.frame_ids, self.frame_region_counts)
        local_offsets = np.stack(np.meshgrid(np.arange(2), np.arange(2), indexing='ij'), axis=-1)
        for group in groups:
            first, stop = int(offsets[group['start']]), int(offsets[group['end']])
            target = group['global_img_offset'] * rows * cols
            selected = slice(target, target + stop - first)
            tiles[selected] = self.tiles_rgb[first:stop]
            region_indices[selected] = np.arange(first, stop)
            boxes = self.regions[first:stop, 1:]
            anchors = (boxes[:, :2] + boxes[:, 2:] // 2) // 16 - 1
            positions[selected, :, :, 0] = source_ids[first:stop, None, None]
            positions[selected, :, :, 1:] = anchors[:, None, None, :] + local_offsets
        canvases = tiles.reshape(count, rows, cols, 32, 32, 3).transpose(0, 1, 3, 2, 4, 5)
        positions = positions.reshape(count, rows, cols, 2, 2, 3).transpose(0, 1, 3, 2, 4, 5)
        arrays = (np.ascontiguousarray(canvases.reshape(count, height, width, 3)),
                  np.ascontiguousarray(positions.reshape(-1, 3)), region_indices)
        seconds = time.perf_counter() - started
        self.summary.setdefault('timings', {})['canvas_build'] = seconds
        return arrays

    @property
    def canvases_rgb(self) -> np.ndarray:
        return self._canvas_arrays[0]

    @property
    def src_patch_positions(self) -> np.ndarray:
        return self._canvas_arrays[1]

    @property
    def src_region_indices(self) -> np.ndarray:
        return self._canvas_arrays[2]

    @property
    def frame_tile_offsets(self) -> np.ndarray:
        return np.concatenate(([0], np.cumsum(self.frame_region_counts)))

    @property
    def tile_patch_regions(self) -> np.ndarray:
        """Per-tile (frame ordinal, patch y, patch x, patch height, patch width)."""
        frame_ordinals = np.repeat(np.arange(len(self.frame_ids)), self.frame_region_counts)
        return np.column_stack((frame_ordinals, self.regions[:, 1:] // 16)).astype(np.int64)

    @property
    def timings(self) -> dict:
        return dict(self.summary.get('timings', {}))


@dataclass
class SampledVideo:
    video: str
    frame_ids: np.ndarray
    source_fps: float
    sample_fps: float
    output_hw: tuple[int, int]
    timings: dict


def encode_sampled_video(video: str, output: str, config: CodecMergeConfig | None = None,
                         frame_ids: Sequence[int] | None = None) -> SampledVideo:
    from .cv_reader_fast import read_video_fast_selected_segment
    from codec_selector.codec_patch_gop.utils import smart_resize
    from codec_selector.codec_patch_gop.video_probe import get_total_frames_fps

    config = config or CodecMergeConfig()
    total, source_fps, height, width = get_total_frames_fps(video)
    if total < 1 or source_fps <= 0:
        raise ValueError('source video must have a positive frame count and FPS')
    ids = (np.linspace(0, total-1, min(total, config.num_sampled_frames), dtype=np.int64)
           if frame_ids is None else np.asarray(frame_ids, np.int64))
    if ids.ndim != 1 or len(ids) < 1 or ids[0] < 0 or ids[-1] >= total or (np.diff(ids) <= 0).any():
        raise ValueError('frame_ids must be sorted unique indices inside the source video')
    output_hw = smart_resize(height, width, factor=32, max_pixels=config.max_pixels)
    height, width = output_hw
    sample_fps = float(source_fps*(len(ids)-1)/(ids[-1]-ids[0])) if len(ids) > 1 else source_fps
    rate = str(Fraction(str(sample_fps)).limit_denominator(1000000))
    encoder_threads = config.encoder_threads or config.thread_count
    frame_threads = config.encoder_frame_threads or encoder_threads
    command = ['ffmpeg', '-n', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
               '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-framerate', rate,
               '-i', '-', '-an', '-c:v', 'libx265', '-preset', config.encoder_preset,
               '-pix_fmt', 'gbrp', '-threads', str(encoder_threads), '-x265-params',
               f'lossless=1:pools={encoder_threads}:frame-threads={frame_threads}:'
               f'wpp={int(config.encoder_wpp)}:ctu=64:'
               f'min-cu-size=8:bframes=0:ref=3:keyint={config.max_gop_frames}:'
               f'min-keyint={config.min_gop_frames}:scenecut=40:open-gop=0:log-level=error',
               '-fps_mode', 'passthrough', '-enc_time_base', str(1/Fraction(rate)),
               '-tag:v', 'hvc1', str(output)]
    started = time.perf_counter(); decode_seconds = write_seconds = 0.0
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as process:
            try:
                for start in range(0, len(ids), config.decode_chunk_frames):
                    chunk = ids[start:start+config.decode_chunk_frames].tolist()
                    tick = time.perf_counter()
                    items = read_video_fast_selected_segment(str(video), chunk, chunk[0], chunk[-1],
                        export_pixels=1, out_h=height, out_w=width,
                        thread_count=config.thread_count, thread_type='frame')
                    if [int(i['frame_idx']) for i in items] != chunk:
                        raise RuntimeError('native decoder did not return every sampled source frame')
                    decode_seconds += time.perf_counter()-tick
                    tick = time.perf_counter()
                    for item in items:
                        process.stdin.write(memoryview(item['pixels']))
                    write_seconds += time.perf_counter()-tick
                process.stdin.close()
                if process.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors='replace'))
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                raise
    encoded = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=r_frame_rate', '-of', 'json', str(output)], text=True))
    encoded_fps = float(Fraction(encoded['streams'][0]['r_frame_rate']))
    return SampledVideo(str(output), ids, source_fps, encoded_fps, output_hw,
        {'source_decode': decode_seconds, 'encoder_write_wait': write_seconds,
         'sample_and_encode': time.perf_counter()-started})


def pool_regions(frame_rgb: np.ndarray, regions: np.ndarray, tile_size: int = 32) -> np.ndarray:
    return np.stack([cv2.resize(frame_rgb[y:y+h, x:x+w], (tile_size, tile_size),
                                interpolation=cv2.INTER_AREA)
                     for y, x, h, w in regions])


def merge_decoded_gop(items: Sequence[dict], sample_fps: float, payload_bits: int,
                      config: CodecMergeConfig | None = None,
                      source_frame_ids: Sequence[int] | None = None,
                      source_fps: float | None = None) -> CodecMergeResult:
    if not items or items[0].get('pict_type') != 'I' or any(i.get('pict_type') == 'B' for i in items):
        raise ValueError('a complete no-B GOP starting with I is required')
    if any(i.get('pict_type') == 'I' for i in items[1:]):
        raise ValueError('merge_decoded_gop accepts exactly one GOP')
    return _merge_decoded_group(items, sample_fps, payload_bits, config, source_frame_ids, source_fps)


def _merge_decoded_group(items: Sequence[dict], sample_fps: float, payload_bits: int,
                         config: CodecMergeConfig | None = None,
                         source_frame_ids: Sequence[int] | None = None,
                         source_fps: float | None = None) -> CodecMergeResult:
    config = config or CodecMergeConfig()
    if not items or any(i.get('pict_type') not in {'I', 'P'} for i in items):
        raise ValueError('a nonempty group of I/P frames is required')
    started = time.perf_counter()
    height, width = items[0]['pixels'].shape[:2]
    if height % 32 or width % 32 or any(i['pixels'].shape[:2] != (height, width) for i in items):
        raise ValueError('GOP frames must have matching dimensions aligned to32')
    blocks = np.asarray([(y, x, 32, 32)
                         for y in range(0, height, 32) for x in range(0, width, 32)], np.int32)
    boxes = [blocks] * len(items)
    try:
        costs = [i['bitcost']['sub_mb_bit_cost'] for i in items]
    except (KeyError, TypeError) as error:
        raise ValueError('native spatial bitcost export is required') from error
    tick = time.perf_counter()
    merged = allocate_bitcost_patches(boxes, costs, payload_bits,
        max_region_size=config.max_region_size,
        protected_frames=[index for index, item in enumerate(items) if index == 0 or item['pict_type'] == 'I'])
    allocation_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    tiles = [pool_regions(i['pixels'][..., ::-1], b) for i, b in zip(items, merged.regions)]
    sample_ids = [int(i['frame_idx']) for i in items]
    source_ids = np.asarray(sample_ids if source_frame_ids is None else source_frame_ids, np.int64)
    if source_ids.shape != (len(items),):
        raise ValueError('one source frame ID per decoded frame is required')
    rate = source_fps if source_fps is not None else sample_fps
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError('positive source FPS is required')
    regions = np.concatenate([np.column_stack((np.full(len(b), fid), b))
                              for fid, b in zip(sample_ids, merged.regions)])
    summary = {**merged.summary, 'first_sample_frame': sample_ids[0],
        'output_hw': list(items[0]['pixels'].shape[:2]), 'source_fps': rate,
        'frames': len(items), 'picture_types': [i['pict_type'] for i in items],
        'region_coordinates': 'sample_frame_index,y,x,height,width in prepared RGB',
        'visual_token_accounting': 'one RGB32 tile ->four patches16 ->one spatial-merged token',
        'merge_algorithm': 'bitcost_only',
        'timings': {'bitcost_allocation': allocation_seconds,
                    'pool': time.perf_counter()-tick, 'merge_total': time.perf_counter()-started}}
    return CodecMergeResult(np.concatenate(tiles), regions, source_ids, source_ids/rate,
        np.asarray([len(b) for b in merged.regions], np.int32),
        np.asarray([0, len(items)], np.int64), summary, config.images_per_group,
        np.stack([item['pixels'][..., ::-1] for item in items]) if config.return_full_frames else None)


def _read_encoded_gop(task):
    from .cv_reader_fast import read_video_fast_selected_segment
    video, first, end, fps, config, ids, source_fps, bits, index, output_hw, probe_seconds = task
    tick = time.perf_counter()
    items = read_video_fast_selected_segment(str(video), list(range(first, end)), first, end-1,
        thread_count=config.thread_count, thread_type='slice',
        export_pixels=1, export_bitcost=1)
    if [int(i['frame_idx']) for i in items] != list(range(first, end)):
        raise RuntimeError('native decoder did not return the complete encoded GOP')
    decode_seconds = time.perf_counter()-tick
    return items, ids, {'gop_index': index, 'output_hw': output_hw,
        'sample_fps': fps, 'source_fps': source_fps or fps}, {
        'encoded_decode': decode_seconds, 'packet_probe': probe_seconds}


def _merge_encoded_gop(task) -> CodecMergeResult:
    items, ids, summary, timings = _read_encoded_gop(task)
    result = merge_decoded_gop(items, summary['sample_fps'], task[7], task[4], ids, summary['source_fps'])
    result.summary.update({'gop_index': summary['gop_index'], 'output_hw': summary['output_hw']})
    result.summary['timings'].update(timings)
    return result


def _init_merge_worker():
    import cv2
    cv2.setNumThreads(1)


def iter_encoded_gops(video: str, sample_fps: float, config: CodecMergeConfig | None = None,
                       source_frame_ids: Sequence[int] | None = None,
                       source_fps: float | None = None) -> Iterator[CodecMergeResult]:
    config = config or CodecMergeConfig()
    tick = time.perf_counter()
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_packets', '-show_streams', '-show_entries',
        'packet=pts_time,size,flags:stream=codec_name,width,height,r_frame_rate',
        '-of', 'json', str(video)], text=True))
    packets = probe['packets']; stream = probe['streams'][0]
    if not packets:
        raise ValueError('encoded video contains no video packets')
    if stream['codec_name'] != 'hevc' or any(d % 32 for d in (stream['height'], stream['width'])):
        raise ValueError('encode sampled frames as HEVC at minimum32-aligned resolution')
    encoded_fps = float(Fraction(stream['r_frame_rate']))
    if not math.isclose(encoded_fps, sample_fps, rel_tol=1e-5):
        raise ValueError('sample_fps must match the encoded frame rate')
    pts = np.asarray([float(p['pts_time']) for p in packets])
    if not np.array_equal(np.rint((pts-pts[0])*encoded_fps).astype(np.int64), np.arange(len(pts))):
        raise ValueError('encoded packets must be ordered contiguous frames without B reordering')
    anchors = [i for i, p in enumerate(packets) if 'K' in p['flags']]
    if not anchors or anchors[0] != 0:
        raise ValueError('encoded video must start with a keyframe')
    ids = np.arange(len(packets)) if source_frame_ids is None else np.asarray(source_frame_ids, np.int64)
    if ids.shape != (len(packets),):
        raise ValueError('source frame IDs must match encoded frame count')
    probe_seconds = time.perf_counter()-tick
    tasks = ((video, first, end, encoded_fps, config, ids[first:end], source_fps,
              sum(int(p['size'])*8 for p in packets[first:end]), index,
              [stream['height'], stream['width']], probe_seconds if index == 0 else 0.0)
             for index, (first, end) in enumerate(zip(anchors, anchors[1:]+[len(packets)])))
    if config.adaptive_gop:
        from .encoder_merge import _iter_adaptive_groups

        def decoded():
            if config.merge_workers == 1:
                chunks = (_read_encoded_gop(task) for task in tasks)
                yield from packet_sizes(chunks)
            else:
                with ProcessPoolExecutor(config.merge_workers, initializer=_init_merge_worker) as executor:
                    def chunks():
                        pending = deque()
                        for task in tasks:
                            pending.append(executor.submit(_read_encoded_gop, task))
                            if len(pending) >= config.merge_workers:
                                yield pending.popleft().result()
                        while pending:
                            yield pending.popleft().result()
                    yield from packet_sizes(chunks())

        def packet_sizes(chunks):
            for items, source_ids, summary, timings in chunks:
                first = int(items[0]['frame_idx'])
                for item, packet in zip(items, packets[first:first+len(items)]):
                    item['packet_size'] = int(packet['size'])
                yield items, source_ids, summary, timings

        with closing(_iter_adaptive_groups(decoded(), config)) as groups:
            for items, source_ids, summary, timings in groups:
                result = _merge_decoded_group(items, encoded_fps,
                    sum(item['packet_size']*8 for item in items), config, source_ids, source_fps)
                result.summary.update(summary)
                result.summary['timings'].update(timings)
                yield result
    elif config.merge_workers == 1:
        for task in tasks:
            yield _merge_encoded_gop(task)
    else:
        with ProcessPoolExecutor(config.merge_workers, initializer=_init_merge_worker) as executor:
            pending = deque()
            for task in tasks:
                pending.append(executor.submit(_merge_encoded_gop, task))
                if len(pending) >= config.merge_workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


def iter_codec_merge(video: str, config: CodecMergeConfig | None = None,
                      frame_ids: Sequence[int] | None = None) -> Iterator[CodecMergeResult]:
    config = config or CodecMergeConfig()
    totals = {}
    frames = gops = 0
    complete = False
    try:
        with closing(_iter_codec_merge(video, config, frame_ids)) as iterator:
            while True:
                tick = time.perf_counter()
                try:
                    result = next(iterator)
                except StopIteration:
                    complete = True
                    return
                result.summary['timings']['total'] = time.perf_counter() - tick
                frames += len(result.frame_ids)
                gops += 1
                try:
                    yield result
                finally:
                    for name, seconds in result.timings.items():
                        totals[name] = totals.get(name, 0.0) + seconds
    finally:
        if gops:
            fields = {'total': 'total', 'cv_reader': 'source_decode', 'encoder': 'encoder',
                      'bitcost_allocation': 'bitcost_allocation',
                      'pool': 'pool', 'decode': 'encoded_decode', 'canvas_build': 'canvas_build'}
            stages = ' '.join(f'{label}={totals.get(key, 0.0):.3f}s' for label, key in fields.items())
            print(f"[timing] rank={os.environ.get('RANK', '-')} worker_pid={os.getpid()} "
                  f"video={Path(video).name} frames={frames} gops={gops} complete={int(complete)} "
                  f"{stages} canvas_save=0.000s", flush=True)


def _iter_codec_merge(video: str, config: CodecMergeConfig,
                      frame_ids: Sequence[int] | None) -> Iterator[CodecMergeResult]:
    if config.metadata_source == 'encoder':
        from .encoder_merge import iter_encoder_gops

        yield from iter_encoder_gops(video, config, frame_ids)
        return
    with tempfile.TemporaryDirectory(prefix='codec-merge-') as directory:
        prepared = encode_sampled_video(video, str(Path(directory)/'sampled.mp4'), config, frame_ids)
        for index, result in enumerate(iter_encoded_gops(prepared.video, prepared.sample_fps,
                config, prepared.frame_ids, prepared.source_fps)):
            result.summary.update({'video': str(video), 'sample_fps': prepared.sample_fps,
                                   'source_fps': prepared.source_fps, 'config': asdict(config)})
            if index == 0:
                result.summary['timings'].update(prepared.timings)
            yield result


def run_codec_merge_memory(video: str, config: CodecMergeConfig | None = None,
                            frame_ids: Sequence[int] | None = None) -> CodecMergeResult:
    started = time.perf_counter()
    gops = list(iter_codec_merge(video, config, frame_ids))
    timings = {}
    for gop in gops:
        for name, seconds in gop.timings.items():
            timings[name] = timings.get(name, 0.0)+seconds
    timings['total'] = time.perf_counter()-started
    dense = sum(g.summary['dense_tokens'] for g in gops)
    tokens = sum(g.summary['final_tokens'] for g in gops)
    return CodecMergeResult(np.concatenate([g.tiles_rgb for g in gops]),
        np.concatenate([g.regions for g in gops]), np.concatenate([g.frame_ids for g in gops]),
        np.concatenate([g.frame_timestamps for g in gops]),
        np.concatenate([g.frame_region_counts for g in gops]),
        np.concatenate(([0], np.cumsum([len(g.frame_ids) for g in gops]))),
        {'dense_tokens': dense, 'final_tokens': tokens, 'token_reduction': 1-tokens/dense,
         'merge_algorithm': 'bitcost_only',
         'compression_ceiling_verified': all(g.summary['compression_ceiling_verified'] for g in gops),
         'output_hw': gops[0].summary['output_hw'], 'source_fps': gops[0].summary['source_fps'],
         'sample_fps': gops[0].summary['sample_fps'], 'config': gops[0].summary['config'],
         'timings': timings, 'gops': [g.summary for g in gops]}, gops[0].images_per_group,
        np.concatenate([g.full_frames_rgb for g in gops]) if gops[0].full_frames_rgb is not None else None)
