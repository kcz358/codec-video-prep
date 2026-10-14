"""Regenerate token allocation metadata directly from source videos."""

import argparse
import json
from pathlib import Path

import numpy as np
from codec_video_prep import run_preinfer_memory

parser = argparse.ArgumentParser()
parser.add_argument('videos', type=Path, nargs='+')
parser.add_argument('--out_dir', type=Path, required=True)
args = parser.parse_args()
args.out_dir.mkdir(parents=True, exist_ok=True)

for video in args.videos:
    result = run_preinfer_memory(
        str(video.resolve()), score_source='bitcost_mv', retain_ratio=0.3,
        patch=16, images_per_group=2, grouping_mode='fixed', group_size=32,
        frame_sampling_mode='fps', sample_fps=8, avoid_keyframes=False)
    ids = result.frame_ids
    positions = result.src_patch_positions
    valid = positions[positions[:, 0] >= 0]
    source_ids, patch_counts = np.unique(valid[:, 0], return_counts=True)
    counts = {int(fid): int(count // 4) for fid, count in zip(source_ids, patch_counts)}
    fps = result.summary['fps']
    groups = []
    for group in result.summary['groups']:
        start, end = group['group_start_idx'], group['group_end_idx']
        groups.append({
            'idx': group['group_idx'],
            'start_sec': float(ids[start] / fps),
            'end_sec': float(ids[end - 1] / fps + 1 / 8),
            'tokens': group['selected_tokens'],
            'ratio': group['retained_ratio'],
            'frames': end - start,
            'anchor_frame': group['anchor_frame_id'],
        })
    metadata = {
        'name': video.stem, 'video': str(video.resolve()), 'fps': fps,
        'grid': result.summary['hb_wb'], 'budget': result.summary['token_budget'],
        'groups': groups, 'frame_ids': ids.tolist(),
        'frame_tokens': [counts.get(int(fid), 0) for fid in ids],
    }
    output = args.out_dir / f'{video.stem}_budget.json'
    output.write_text(json.dumps(metadata, indent=2))
    np.savez_compressed(args.out_dir / f'{video.stem}_budget_positions.npz', positions=positions)
    print(output)
