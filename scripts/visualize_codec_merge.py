"""Render merged region selections and their pooled RGB reconstruction."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from codec_video_prep import CodecMergeConfig, iter_codec_merge
from codec_video_prep.cv_reader_fast import read_video_fast_selected_segment


class Movie:
    def __init__(self, path, width, height, fps):
        self.path = path
        self.process = subprocess.Popen([
            'ffmpeg', '-n', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
            '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'fast', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)
        self.frames = 0

    def __enter__(self):
        return self

    def write(self, rgb):
        self.process.stdin.write(memoryview(np.ascontiguousarray(rgb)))
        self.frames += 1

    def __exit__(self, exc_type, exc_value, traceback):
        self.process.stdin.close()
        if self.process.wait() != 0 and exc_type is None:
            raise RuntimeError(f'preview encode failed: {self.path}')


def banner(rgb, label, detail):
    result = np.zeros((rgb.shape[0]+64, rgb.shape[1], 3), np.uint8)
    result[64:] = rgb
    cv2.putText(result, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(result, detail, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, .45, (220, 220, 220), 1, cv2.LINE_AA)
    return result


def render_frame(rgb, boxes, tiles):
    selection = rgb.copy()
    restored = np.empty_like(rgb)
    coverage = np.zeros((rgb.shape[0]//32, rgb.shape[1]//32), np.uint8)
    for (y, x, h, w), tile in zip(boxes, tiles):
        y, x, h, w = map(int, (y, x, h, w))
        coverage[y//32:(y+h)//32, x//32:(x+w)//32] += 1
        restored[y:y+h, x:x+w] = cv2.resize(tile, (w, h), interpolation=cv2.INTER_NEAREST)
        area = h*w//1024
        color = (80, 210, 255) if area == 1 else (255, 190, 50)
        if area > 1:
            crop = selection[y:y+h, x:x+w]
            crop[:] = (crop.astype(np.float32)*.84 + np.asarray(color)*.16).astype(np.uint8)
        cv2.rectangle(selection, (x, y), (x+w-1, y+h-1), color, 1)
        if area > 1 and min(h, w) >= 48:
            cv2.putText(selection, f'{w}x{h}', (x+3, y+15), cv2.FONT_HERSHEY_SIMPLEX,
                        .35, (255, 255, 255), 1, cv2.LINE_AA)
    if not (coverage == 1).all():
        raise RuntimeError('merged regions must cover each sampled pixel exactly once')
    return selection, restored


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=1024)
    parser.add_argument('--preset', default='fast')
    parser.add_argument('--encoder-threads', type=int, default=4)
    parser.add_argument('--playback-fps', type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    config = CodecMergeConfig(num_sampled_frames=args.frames, encoder_preset=args.preset,
        encoder_threads=args.encoder_threads, encoder_frame_threads=args.encoder_threads,
        encoder_wpp=True, metadata_source='encoder', merge_workers=1)
    started = time.perf_counter()
    rows, gops, timings = [], [], {}
    all_boxes, all_ids = [], []
    peak_pending_rgb_frames = 0
    error_sum = squared_sum = pixels_count = 0
    with ExitStack() as stack:
        movies = None
        for result in iter_codec_merge(args.video, config):
            height, width = result.summary['output_hw']
            if movies is None:
                rate = args.playback_fps or result.summary['sample_fps']
                movies = [stack.enter_context(Movie(args.output/name, width*columns, height+64, rate))
                    for name, columns in [('selected_patches.mp4', 1), ('pooled_reconstruction.mp4', 1),
                                          ('comparison.mp4', 3)]]
            peak_pending_rgb_frames = max(peak_pending_rgb_frames, result.summary['peak_pending_rgb_frames'])
            source = read_video_fast_selected_segment(args.video, result.frame_ids.tolist(),
                int(result.frame_ids[0]), int(result.frame_ids[-1]), export_pixels=1,
                out_h=height, out_w=width, thread_count=1, thread_type='frame')
            if [int(i['frame_idx']) for i in source] != result.frame_ids.tolist():
                raise RuntimeError('source preview frames must match merged sample positions')
            offsets = result.frame_tile_offsets
            for index, (item, stamp, picture) in enumerate(zip(source, result.frame_timestamps,
                                                               result.summary['picture_types'])):
                a, b = offsets[index:index+2]
                boxes = result.regions[a:b, 1:]
                rgb = np.ascontiguousarray(item['pixels'][..., ::-1])
                selected, restored = render_frame(rgb, boxes, result.tiles_rgb[a:b])
                detail = (f'GOP {result.summary["gop_index"]} | {picture} | source {stamp:.2f}s | '
                          f'tokens {len(boxes)}/{height*width//1024}')
                panels = [banner(rgb, 'Sampled source RGB', detail),
                          banner(selected, 'Selected regions: orange=merged, blue=32x32', detail),
                          banner(restored, 'Pooled RGB reconstruction', detail)]
                movies[0].write(panels[1]); movies[1].write(panels[2])
                movies[2].write(np.concatenate(panels, axis=1))
                delta = restored.astype(np.float32)-rgb.astype(np.float32)
                error_sum += float(np.abs(delta).sum(dtype=np.float64))
                squared_sum += float(np.square(delta).sum(dtype=np.float64))
                pixels_count += delta.size
                rows.append({'sample_index': int(result.regions[a, 0]),
                    'source_frame_id': int(item['frame_idx']), 'source_seconds': float(stamp),
                    'gop': result.summary['gop_index'], 'picture_type': picture, 'tokens': len(boxes)})
                if len(rows) == 1 or (picture == 'P' and not (args.output/'preview.png').exists()):
                    cv2.imwrite(str(args.output/'preview.png'), np.concatenate(panels, axis=1)[..., ::-1])
            gops.append(result.summary)
            all_boxes.append(result.regions); all_ids.extend(result.frame_ids.tolist())
            for name, seconds in result.timings.items():
                timings[name] = timings.get(name, 0)+seconds
            print(json.dumps({'gops': len(gops), 'frames': len(rows),
                'tokens': sum(r['tokens'] for r in rows), 'seconds': time.perf_counter()-started}), flush=True)
    tokens = sum(r['tokens'] for r in rows)
    dense = sum(g['dense_tokens'] for g in gops)
    for movie in movies:
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames,width,height', '-of', 'json', str(movie.path)], text=True))['streams'][0]
        if int(probe['nb_frames']) != len(rows):
            raise RuntimeError('preview video must preserve all sampled frames')
    np.savez_compressed(args.output/'regions.npz', regions=np.concatenate(all_boxes),
                        source_frame_ids=np.asarray(all_ids, np.int64))
    report = {'source_video': args.video, 'config': asdict(config), 'frames': len(rows),
        'source_frame_ids': all_ids, 'sample_fps': gops[0]['sample_fps'], 'playback_fps': rate,
        'output_hw': [height, width], 'tokens': tokens, 'dense_tokens': dense,
        'token_reduction': 1-tokens/dense, 'under100k': tokens < 100000,
        'complete_coverage_verified': True,
        'compression_ceiling_verified': all(g['compression_ceiling_verified'] for g in gops),
        'reconstruction': '32x32 pooled RGB expanded into region using nearest-neighbor; no learned decoder',
        'mae': error_sum/pixels_count, 'psnr': float(10*np.log10(255**2/(squared_sum/pixels_count))) if squared_sum else None,
        'timings': timings, 'render_wall_seconds': time.perf_counter()-started,
        'peak_pending_rgb_frames': peak_pending_rgb_frames, 'gops': gops, 'frame_records': rows}
    with (args.output/'report.json').open('x') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({key: report[key] for key in ('frames', 'tokens', 'token_reduction', 'mae', 'psnr')}))


if __name__ == '__main__':
    main()
