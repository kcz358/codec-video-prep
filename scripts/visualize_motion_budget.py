"""Compare bitcost and motion selections at an equal visual token budget."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from codec_video_prep import run_preinfer_memory
from codec_video_prep.cv_reader_fast import read_video_fast_selected

parser = argparse.ArgumentParser()
parser.add_argument("video")
parser.add_argument("output")
parser.add_argument("--video_output", default="")
parser.add_argument("--label", default="")
parser.add_argument("--ratio", type=float, default=0.3)
parser.add_argument("--seconds", type=float, nargs="+", default=[1, 4, 8, 12])
args = parser.parse_args()
options = dict(frame_sampling_mode="fps", sample_fps=8, patch=16, images_per_group=2,
               grouping_mode="fixed", group_size=32, max_pixels=153664, avoid_keyframes=False,
               retain_ratio=args.ratio)
results = [run_preinfer_memory(args.video, score_source=source, **options)
           for source in ["bitcost", "bitcost_mv"]]
h, w = results[0].summary["processed_hw"]
fps = results[0].summary["fps"]
ids = results[0].frame_ids
selected_ids = [int(ids[np.argmin(np.abs(ids / fps - second))]) for second in args.seconds]
frames = read_video_fast_selected(args.video, selected_ids, export_pixels=1, out_w=w, out_h=h)
lookup = {f["frame_idx"]: f["pixels"][..., ::-1] for f in frames}
cell_w = 400
cell_h = round(h / w * cell_w)
page = Image.new('RGB', (len(selected_ids) * cell_w, 90 + 3 * (cell_h + 45)), 'white')
draw = ImageDraw.Draw(page)
draw.text((12, 10), f'{args.label} | Equal budget: keep {args.ratio:.0%} of sampled visual tokens | 8 fps | 32-frame groups', fill='black')
draw.text((12, 30), 'Green = selected 2x2 patch block. Full anchors are included in the total budget.', fill='black')
for row, (label, result) in enumerate(zip(['Original', 'Bitcost', 'Bitcost + MV'], [None] + results)):
    draw.text((12, 56 + row * (cell_h + 45)), label, fill='black')
    positions = None if result is None else result.src_patch_positions
    for col, fid in enumerate(selected_ids):
        rgb = lookup[fid].copy()
        coords = np.empty((0, 2), dtype=np.int32) if positions is None else positions[positions[:, 0] == fid, 1:]
        mask = np.zeros((h, w), bool)
        for ph, pw in coords:
            mask[ph * 16:(ph + 1) * 16, pw * 16:(pw + 1) * 16] = True
        if result is None:
            mask[:] = True
        rgb = (rgb.astype(np.float32) * np.where(mask[..., None], 1.0, 0.3)).astype(np.uint8)
        view = Image.fromarray(rgb)
        vd = ImageDraw.Draw(view)
        blocks = np.unique(coords // 2, axis=0)
        for bh, bw in blocks:
            vd.rectangle((bw * 32, bh * 32, (bw + 1) * 32 - 1, (bh + 1) * 32 - 1), outline=(20,255,100), width=1)
        x, y = col * cell_w, 84 + row * (cell_h + 45)
        page.paste(view.resize((cell_w, cell_h)), (x, y))
        draw.text((x + 8, y + cell_h + 6), f'{fid/fps:.2f}s' if result is None else f'{fid/fps:.2f}s: {len(blocks)} blocks', fill='black')
output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
page.save(output)
print(output)
print('Group tokens:', [g['selected_tokens'] for g in results[1].summary['groups']])

if args.video_output:
    output_video = Path(args.video_output)
    output_video.parent.mkdir(parents=True, exist_ok=True)
    frames = read_video_fast_selected(args.video, ids.tolist(), export_pixels=1, out_w=w, out_h=h)
    lookup = {f["frame_idx"]: f["pixels"][..., ::-1] for f in frames}
    coordinates = []
    for result in results:
        positions = result.src_patch_positions
        coordinates.append({int(fid): positions[positions[:, 0] == fid, 1:]
                            for fid in ids})
    width = 384
    height = round(h / w * width / 2) * 2
    row_height = height + 32
    encoder = subprocess.Popen([
        '/usr/bin/ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width * 3}x{row_height}', '-r', '8', '-i', 'pipe:0',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '19', '-pix_fmt', 'yuv420p',
        str(output_video)], stdin=subprocess.PIPE)
    for fid in ids:
        page = Image.new('RGB', (width * 3, row_height), 'white')
        draw = ImageDraw.Draw(page)
        original = lookup[int(fid)]
        for col, label in enumerate(['Original', 'Bitcost', 'Bitcost + MV']):
            rgb = original.copy()
            blocks = []
            if col:
                coords = coordinates[col - 1][int(fid)]
                mask = np.zeros((h, w), bool)
                for ph, pw in coords:
                    mask[ph * 16:(ph + 1) * 16, pw * 16:(pw + 1) * 16] = True
                rgb = (rgb.astype(np.float32) * np.where(mask[..., None], 1., .3)).astype(np.uint8)
                blocks = np.unique(coords // 2, axis=0)
            view = Image.fromarray(rgb)
            vd = ImageDraw.Draw(view)
            for bh, bw in blocks:
                vd.rectangle((bw * 32, bh * 32, (bw + 1) * 32 - 1, (bh + 1) * 32 - 1),
                             outline=(20, 255, 100), width=1)
            page.paste(view.resize((width, height)), (col * width, 32))
            text = f'{label} | {int(fid) / fps:.2f}s'
            if col:
                text += f' | {len(blocks)} blocks | keep {args.ratio:.0%}'
            draw.text((col * width + 8, 8), text, fill='black')
        encoder.stdin.write(np.asarray(page).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('Comparison video encoding failed')
    print(output_video)
