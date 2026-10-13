"""Plot measured group and frame token allocations from wheel outputs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from codec_video_prep.cv_reader_fast import read_video_fast_selected

parser = argparse.ArgumentParser()
parser.add_argument('artifact_dir', type=Path)
args = parser.parse_args()
root = args.artifact_dir
clips = [json.loads((root / (name + '_budget.json')).read_text())
         for name in ['JSUF4', 'S6MPZ', 'KRF68']]
labels = ['Cleaning, sitting and drinking', 'Eating and phone', 'Walking and dressing']
fig, axes = plt.subplots(3, 2, figsize=(15, 10), gridspec_kw={'width_ratios': [1, 1.25]})
for row, (clip, label) in enumerate(zip(clips, labels)):
    groups = clip['groups']
    ratios = np.array([g['ratio'] for g in groups]) * 100
    tokens = np.array([g['tokens'] for g in groups])
    x = np.arange(len(groups))
    ax = axes[row, 0]
    bars = ax.bar(x, ratios, color='#2177b8', width=.7)
    ax.axhline(30, color='#c96d19', linestyle='--', linewidth=1.4, label='Whole-video target: 30%')
    for bar, ratio, count in zip(bars, ratios, tokens):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.0,
                f'{ratio:.1f}%\n{count:,}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x, [f'{g["start_sec"]:.0f}-{g["end_sec"]:.0f}' for g in groups], fontsize=9)
    ax.set_ylim(0, 65)
    ax.set_ylabel('Retained visual tokens (%)')
    ax.set_xlabel('Group time range (seconds)')
    ax.set_title(f'{clip["name"]}: {label}', loc='left', fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)
    if row == 0:
        ax.legend(loc='upper right', frameon=False, fontsize=9)
    ax = axes[row, 1]
    times = np.asarray(clip['frame_ids']) / clip['fps']
    counts = np.asarray(clip['frame_tokens'])
    anchor_ids = {g['anchor_frame'] for g in groups}
    anchor_mask = np.isin(clip['frame_ids'], list(anchor_ids))
    ax.vlines(times[~anchor_mask], 0, counts[~anchor_mask], colors='#2177b8', linewidth=1)
    ax.scatter(times[anchor_mask], counts[anchor_mask], color='#c96d19', marker='^', s=22,
               label='Full-frame anchor', zorder=4)
    for g in groups[1:]:
        ax.axvline(g['start_sec'], color='#aaaaaa', linewidth=.5, alpha=.6)
    full = clip['grid'][0] * clip['grid'][1] // 4
    ax.set_ylim(0, full * 1.13)
    ax.set_xlim(0, times[-1] + .125)
    ax.set_ylabel('Visual tokens per sampled frame')
    ax.set_xlabel('Time (seconds)')
    budget = clip['budget']
    ax.set_title(f'{budget["dense_visual_tokens"]:,} -> {budget["retained_visual_tokens"]:,} tokens; '
                 f'{np.count_nonzero(counts == 0)}/{len(counts)} frames keep 0', loc='left', fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)
    if row == 0:
        ax.legend(loc='upper right', frameon=False, fontsize=9)
fig.suptitle('Bitcost + MV | same 30% video budget | 8 fps | 32 sampled frames per group', fontsize=15, y=.995)
fig.tight_layout(rect=[0, 0, 1, .97])
fig.savefig(root/'variable_token_allocations.png', dpi=130, facecolor='white')
print(root/'variable_token_allocations.png')

for clip, seconds in zip(clips[:2], [[6, 14, 22, 26], [6, 14, 30, 34]]):
    ids = np.asarray(clip['frame_ids'])
    selected = [int(ids[np.argmin(np.abs(ids/clip['fps']-second))]) for second in seconds]
    positions = np.load(root/(clip['name']+'_budget_positions.npz'))['positions']
    gh, gw = clip['grid']; h, w = gh*16, gw*16
    frames = read_video_fast_selected(clip['video'], selected, export_pixels=1, out_w=w, out_h=h)
    lookup = {f['frame_idx']: f['pixels'][..., ::-1] for f in frames}
    cw, ch = 400, round(h/w*400)
    page = Image.new('RGB',(cw*4,100+2*(ch+30)), 'white');d=ImageDraw.Draw(page)
    d.text((12,10),f'{clip["name"]} | Bitcost + MV | Whole-video retention: 30%',fill='black')
    for col,fid in enumerate(selected):
        group=next(g for g in clip['groups'] if g['start_sec']<=fid/clip['fps']<g['end_sec'])
        coords=positions[positions[:,0]==fid,1:]
        rgb=lookup[fid]
        d.text((col*cw+8,35),f'Group {group["start_sec"]:.0f}-{group["end_sec"]:.0f}s: '
               f'{group["tokens"]:,} tokens / {group["ratio"]:.1%}',fill='black')
        d.text((col*cw+8,55),f'Frame {fid/clip["fps"]:.2f}s: {len(coords)//4} tokens',fill='black')
        page.paste(Image.fromarray(rgb).resize((cw,ch)),(col*cw,80))
        mask=np.zeros((h,w),bool)
        for ph,pw in coords:mask[ph*16:(ph+1)*16,pw*16:(pw+1)*16]=True
        view=Image.fromarray((rgb*np.where(mask[...,None],1.,.3)).astype(np.uint8))
        vd=ImageDraw.Draw(view)
        for bh,bw in np.unique(coords//2,axis=0):
            vd.rectangle((bw*32,bh*32,(bw+1)*32-1,(bh+1)*32-1),outline=(20,255,100),width=1)
        page.paste(view.resize((cw,ch)),(col*cw,110+ch))
    page.save(root/(clip['name']+'_variable_budget_patches.png'))
    print(root/(clip['name']+'_variable_budget_patches.png'))
