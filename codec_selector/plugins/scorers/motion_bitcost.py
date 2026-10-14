"""Clip-wide bitcost and codec motion scoring."""

import numpy as np


def _normalize(maps, percentile=95.0, floor=1e-6):
    values = np.concatenate([m.reshape(-1) for m in maps])
    positive = values[values > 0]
    scale = max(float(np.percentile(positive, percentile)) if positive.size else 0.0, floor)
    return [np.clip(m / scale, 0, 1).astype(np.float32) for m in maps], scale


def _block_mean_weights(source_size, output_size, side):
    indices = np.floor(np.arange(output_size) * source_size / output_size).astype(np.int32)
    rows = np.repeat(np.arange(output_size // side), side)
    weights = np.zeros((output_size // side, source_size), dtype=np.float32)
    np.add.at(weights, (rows, indices), 1.0 / side)
    return weights


def motion_bitcost_block_scores(items, out_h, out_w, patch, block_size, fps,
                                bitcost_grid, motion_weight, compensate):
    bc_maps, motion_maps = [], []
    valid_cells = missing_dt = 0
    for item in items:
        grid = bitcost_grid
        if grid in {"adaptive", "auto"}:
            grid = "ctu" if "ctu_bit_cost" in item else "mb"
        key = {"sub": "sub_mb_bit_cost", "mb": "mb_bit_cost", "ctu": "ctu_bit_cost"}.get(grid)
        if key not in item:
            key = next((k for k in ("sub_mb_bit_cost", "mb_bit_cost", "ctu_bit_cost") if k in item), None)
        if key is None:
            raise RuntimeError("Missing bitcost map for motion scoring")
        bc_maps.append(np.log1p(np.maximum(np.asarray(item[key], dtype=np.float32), 0)))
        motion = item.get("motion")
        if motion is None and motion_weight == 0:
            motion_maps.append(np.zeros_like(bc_maps[-1]))
            continue
        if motion is None:
            raise RuntimeError("Missing codec motion map; install the motion-enabled wheel")
        motion = np.asarray(motion, dtype=np.float32)
        valid = motion[..., 3] > 0
        dt = motion[..., 2]
        fallback = np.abs(dt) < 1e-6
        missing_dt += int(np.count_nonzero(valid & fallback))
        valid_cells += int(valid.sum())
        dt = np.where(fallback, 1.0 / max(float(fps), 1e-6), dt)
        velocity = -motion[..., :2] / dt[..., None]
        source_h, source_w = item["source_hw"]
        velocity[..., 0] *= out_w / source_w
        velocity[..., 1] *= out_h / source_h
        velocity[~valid] = 0
        if compensate == "median" and valid.any():
            velocity[valid] -= np.median(velocity[valid], axis=0)
        magnitude = np.linalg.norm(velocity, axis=-1)
        magnitude[~valid] = 0
        motion_maps.append(magnitude.max(axis=-1))
    bc_maps, bc_scale = _normalize(bc_maps)
    motion_maps, motion_scale = _normalize(motion_maps, floor=1.0)
    side = int(patch) * int(block_size)
    scores = []
    weight_cache = {}
    for bc, motion in zip(bc_maps, motion_maps):
        reduced = []
        for signal in (bc, motion):
            if signal.shape not in weight_cache:
                weight_cache[signal.shape] = (
                    _block_mean_weights(signal.shape[0], out_h, side),
                    _block_mean_weights(signal.shape[1], out_w, side))
            wy, wx = weight_cache[signal.shape]
            reduced.append(wy @ signal @ wx.T)
        scores.append((1.0 - motion_weight) * reduced[0] + motion_weight * reduced[1])
    return scores, {"bitcost_log_scale": bc_scale, "motion_pixels_per_second_scale": motion_scale,
                    "valid_reference_cells": valid_cells, "missing_reference_dt_cells": missing_dt,
                    "motion_weight": motion_weight, "motion_compensate": compensate}
