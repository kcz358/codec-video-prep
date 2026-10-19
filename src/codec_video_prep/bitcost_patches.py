"""Allocate GOP RGB patch counts using measured codec payload bits."""

from dataclasses import dataclass
import heapq
import math
from typing import Sequence

import numpy as np


@dataclass
class BitcostPatchResult:
    regions: list[np.ndarray]
    region_bits: list[np.ndarray]
    extra_merged: list[np.ndarray]
    summary: dict


def allocate_bitcost_patches(regions: list[np.ndarray], bitcosts: list[np.ndarray],
                             payload_bits: int, tile_size: int = 32,
                             max_region_size: int = 256, *,
                             protected_frames: Sequence[int] = ()) -> BitcostPatchResult:
    if not regions or len(regions) != len(bitcosts) or payload_bits < 1:
        raise ValueError('matching nonempty frame regions/bitcosts and positive payload bits required')
    if tile_size != 32 or max_region_size < tile_size or max_region_size % tile_size:
        raise ValueError('minimum tile32 and maximum region size aligned to32 required')
    protected_frames = frozenset(protected_frames)
    if any(frame < 0 or frame >= len(regions) for frame in protected_frames):
        raise ValueError('protected frame indices must be inside the GOP')
    nodes = {}; origins = {}; right_edges = {}; bottom_edges = {}; heap = []
    next_id = 0; dense = 0; tables = []
    for frame, (boxes, costs) in enumerate(zip(regions, bitcosts)):
        costs = np.asarray(costs, np.float64)
        if costs.ndim != 2 or not np.isfinite(costs).all() or min(costs.shape) == 0:
            raise ValueError('finite 4x4 codec bitcost maps required')
        height, width = costs.shape[0]*4, costs.shape[1]*4
        if height % 32 or width % 32:
            raise ValueError('codec bitcost dimensions must describe a minimum32 aligned frame')
        coverage = np.zeros((height//32, width//32), np.uint8)
        table = np.pad(costs.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        tables.append(table); dense += height*width//1024
        for y, x, h, w in boxes:
            y, x, h, w = map(int, (y, x, h, w))
            if min(h, w) < 32 or any(v % 32 for v in (y, x, h, w)) or not (
                    0 <= y < y+h <= height and 0 <= x < x+w <= width):
                raise ValueError('input regions must align to32 and lie inside each frame')
            coverage[y//32:(y+h)//32, x//32:(x+w)//32] += 1
            nodes[next_id] = (frame, y, x, h, w, False); next_id += 1
        if not (coverage == 1).all():
            raise ValueError('input regions must partition each frame exactly once')
    raw_bits = dense*tile_size*tile_size*24
    floor_tokens = max(len(regions), math.ceil(payload_bits/(tile_size*tile_size*24)))
    initial = len(nodes)
    if floor_tokens > initial:
        raise ValueError('old regions already exceed the requested codec compression ceiling')

    def bits(frame, y, x, h, w):
        t = tables[frame]; y0, x0, y1, x1 = y//4, x//4, (y+h)//4, (x+w)//4
        return max(0.0, float(t[y1, x1]-t[y0, x1]-t[y1, x0]+t[y0, x0]))

    def register(index):
        frame, y, x, h, w, _ = nodes[index]
        origins[frame, y, x] = index
        right_edges[frame, y, x+w] = index
        bottom_edges[frame, y+h, x] = index

    def unregister(index):
        frame, y, x, h, w, _ = nodes[index]
        del origins[frame, y, x]; del right_edges[frame, y, x+w]; del bottom_edges[frame, y+h, x]

    def candidate(a, b):
        if a is None or b is None or a == b: return
        fa, ay, ax, ah, aw, _ = nodes[a]; fb, by, bx, bh, bw, _ = nodes[b]
        if fa != fb or fa in protected_frames: return
        if ay == by and ah == bh and (ax+aw == bx or bx+bw == ax):
            box = (ay, min(ax, bx), ah, aw+bw)
        elif ax == bx and aw == bw and (ay+ah == by or by+bh == ay):
            box = (min(ay, by), ax, ah+bh, aw)
        else: return
        if max(box[2:]) > max_region_size: return
        cost = bits(fa, *box)
        heapq.heappush(heap, (cost, fa, *box, min(a, b), max(a, b)))

    def neighbors(index):
        frame, y, x, h, w, _ = nodes[index]
        for other in (origins.get((frame, y, x+w)), origins.get((frame, y+h, x)),
                      right_edges.get((frame, y, x)), bottom_edges.get((frame, y, x))):
            candidate(index, other)

    for index in nodes: register(index)
    for index in nodes: neighbors(index)
    merges = 0
    while len(nodes) > floor_tokens and heap:
        _, frame, y, x, h, w, a, b = heapq.heappop(heap)
        if a not in nodes or b not in nodes: continue
        unregister(a); unregister(b); del nodes[a]; del nodes[b]
        nodes[next_id] = (frame, y, x, h, w, True)
        register(next_id); neighbors(next_id); next_id += 1; merges += 1
    output = []; output_bits = []; changed = []
    for frame in range(len(regions)):
        selected = sorted((v for v in nodes.values() if v[0] == frame), key=lambda v: v[1:3])
        output.append(np.asarray([v[1:5] for v in selected], np.int32))
        output_bits.append(np.asarray([bits(frame, *v[1:5]) for v in selected], np.float64))
        changed.append(np.asarray([v[5] for v in selected], bool))
    final = len(nodes)
    assert final >= floor_tokens and final <= initial
    return BitcostPatchResult(output, output_bits, changed, {
        'dense_tokens': dense, 'initial_tokens': initial, 'target_tokens': floor_tokens,
        'final_tokens': final, 'extra_token_savings': merges, 'target_reached': final == floor_tokens,
        'payload_bits': payload_bits, 'raw_rgb_bits': raw_bits,
        'codec_compression_factor': raw_bits/payload_bits, 'token_compression_factor': dense/final,
        'compression_ceiling_verified': dense/final <= raw_bits/payload_bits+1e-12,
        'priority': 'lowest summed codec bitcost per saved token; two adjacent regions ->one',
        'bitcost_source': 'native 4x4 spatial attribution of CABAC stream position; region sum clamped at0',
        'max_region_size': max_region_size})
