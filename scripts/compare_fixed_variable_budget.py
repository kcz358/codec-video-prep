"""Compare equal total budgets with fixed and dynamic group allocation."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost
from codec_selector.plugins.scorers.motion_bitcost import motion_bitcost_block_scores

parser = argparse.ArgumentParser()
parser.add_argument('artifact_dir', type=Path)
args = parser.parse_args()
root = args.artifact_dir
clip = json.loads((root/'JSUF4_budget.json').read_text())
ids = np.asarray(clip['frame_ids'])
gh, gw = clip['grid']; h, w = gh*16, gw*16
items = cv_reader_fetch_bitcost(clip['video'], ids.tolist(), export_pixels=1, export_motion=1, out_w=w, out_h=h)
scores, _ = motion_bitcost_block_scores(items, h, w, 16, 2, clip['fps'], 'adaptive', .5, 'median')
fixed_masks = np.zeros((len(ids), gh//2, gw//2), bool)
full = gh*gw//4
for group in clip['groups']:
    indices = np.flatnonzero((ids/clip['fps'] >= group['start_sec']) & (ids/clip['fps'] < group['end_sec']))
    anchor = int(np.flatnonzero(ids == group['anchor_frame'])[0])
    fixed_masks[anchor] = True
    candidates = indices[indices != anchor]
    values = np.stack([scores[i] for i in candidates]).reshape(-1)
    keep = int(np.floor(.3 * len(indices) * full)) - full
    threshold = np.partition(values, len(values)-keep)[len(values)-keep]
    chosen = np.flatnonzero(values > threshold)
    chosen = np.concatenate((chosen, np.flatnonzero(values == threshold)[:keep-len(chosen)]))
    mask = np.zeros(len(values), bool);mask[chosen] = True
    fixed_masks[candidates] = mask.reshape(-1, gh//2, gw//2)
assert int(fixed_masks.sum()) == clip['budget']['retained_visual_tokens']
positions = np.load(root/'JSUF4_budget_positions.npz')['positions']
chosen_ids = [int(ids[np.argmin(np.abs(ids/clip['fps']-s))]) for s in [6,14,22,26]]
cw, ch = 400, round(h/w*400)
page = Image.new('RGB', (1600, 95+3*(ch+40)), 'white');d=ImageDraw.Draw(page)
d.text((12,10),f'JSUF4 | Same score: bitcost + MV | Both totals: {fixed_masks.sum():,} visual tokens (30%)',fill='black')
d.text((12,30),'Fixed: each group keeps 30%. Variable: all groups share one 30% video budget.',fill='black')
for row,label in enumerate(['Original','Fixed 30% per group','Variable 30% per video']):
    d.text((12,56+row*(ch+40)),label,fill='black')
    for col,fid in enumerate(chosen_ids):
        i=int(np.flatnonzero(ids==fid)[0]);rgb=items[i]['pixels'][...,::-1].copy()
        group=next(g for g in clip['groups'] if g['start_sec']<=fid/clip['fps']<g['end_sec'])
        coords=np.empty((0,2),np.int32)
        if row==1:
            coords=np.argwhere(fixed_masks[i])
        elif row==2:
            coords=np.unique(positions[positions[:,0]==fid,1:]//2,axis=0)
        mask=np.ones((h,w),bool) if row==0 else np.zeros((h,w),bool)
        for bh,bw in coords:mask[bh*32:(bh+1)*32,bw*32:(bw+1)*32]=True
        view=Image.fromarray((rgb*np.where(mask[...,None],1.,.3)).astype(np.uint8));vd=ImageDraw.Draw(view)
        for bh,bw in coords:vd.rectangle((bw*32,bh*32,(bw+1)*32-1,(bh+1)*32-1),outline=(20,255,100),width=1)
        x,y=col*cw,84+row*(ch+40);page.paste(view.resize((cw,ch)),(x,y))
        text=f'{fid/clip["fps"]:.2f}s'
        if row:text+=f' | frame: {len(coords)} tokens | group: '+ ('30%' if row==1 else f'{group["ratio"]:.1%}')
        d.text((x+8,y+ch+6),text,fill='black')
page.save(root/'fixed_vs_variable_patches.png')
print(root/'fixed_vs_variable_patches.png')
