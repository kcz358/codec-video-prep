"""Measure sampled-video encoding and full-coverage GOP merging."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2

from codec_video_prep import CodecMergeConfig, iter_codec_merge, iter_encoded_gops
from codec_video_prep.merge import encode_sampled_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, nargs='+', default=[1024, 2048])
    parser.add_argument('--preset', default='medium')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--merge-workers', type=int, default=1)
    parser.add_argument('--encoder-merge-prefetch', type=int, default=0)
    parser.add_argument('--encoder-threads', type=int)
    parser.add_argument('--encoder-frame-threads', type=int)
    parser.add_argument('--encoder-wpp', action='store_true')
    parser.add_argument('--metadata-source', choices=['encoder', 'decoder'], default='encoder')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    for frames in args.frames:
        config = CodecMergeConfig(num_sampled_frames=frames, encoder_preset=args.preset,
                                  thread_count=args.threads, merge_workers=args.merge_workers,
                                  encoder_threads=args.encoder_threads,
                                  encoder_frame_threads=args.encoder_frame_threads,
                                  encoder_merge_prefetch=args.encoder_merge_prefetch,
                                  encoder_wpp=args.encoder_wpp, metadata_source=args.metadata_source)
        started = time.perf_counter()
        prepared = None
        if args.metadata_source == 'decoder':
            prepared = encode_sampled_video(args.video, str(args.output/f'sampled{frames}.mp4'), config)
            results = iter_encoded_gops(prepared.video, prepared.sample_fps, config,
                                         prepared.frame_ids, prepared.source_fps)
        else:
            results = iter_codec_merge(args.video, config)
        summaries = []
        counts = []
        source_ids = []
        for result in results:
            summaries.append(result.summary)
            counts.extend(result.frame_region_counts.tolist())
            source_ids.extend(result.frame_ids.tolist())
            if len(summaries) % 4 == 0:
                print(json.dumps({'stage': 'merged', 'frames': frames, 'gops': len(summaries),
                                   'tokens': sum(counts)}), flush=True)
        timings = dict(prepared.timings) if prepared else {}
        for gop in summaries:
            for name, seconds in gop['timings'].items():
                timings[name] = timings.get(name, 0)+seconds
        timings['total'] = time.perf_counter()-started
        dense = sum(g['dense_tokens'] for g in summaries)
        tokens = sum(counts)
        payload = sum(g['payload_bits'] for g in summaries)
        report = {'video': args.video, 'config': asdict(config), 'frames': len(counts),
            'source_frame_ids': source_ids, 'sample_fps': prepared.sample_fps if prepared else summaries[0]['sample_fps'],
            'output_hw': list(prepared.output_hw) if prepared else summaries[0]['output_hw'], 'dense_tokens': dense, 'final_tokens': tokens,
            'token_reduction': 1-tokens/dense, 'codec_byte_reduction': 1-payload/(dense*24576),
            'under100k': tokens < 100000, 'timings': timings, 'gops': summaries,
            'frame_region_counts': counts,
            'compression_ceiling_verified': all(g['compression_ceiling_verified'] for g in summaries)}
        with (args.output/f'report{frames}.json').open('x') as stream:
            json.dump(report, stream, indent=2)
        print(json.dumps({k: report[k] for k in ('frames', 'final_tokens', 'token_reduction',
                                                'under100k', 'timings')}), flush=True)


if __name__ == '__main__':
    main()
