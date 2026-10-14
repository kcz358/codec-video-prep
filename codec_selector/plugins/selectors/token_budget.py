"""Select a clip-wide block budget and pack the legacy output arrays."""

import math
import numpy as np

from codec_selector.codec_patch_gop.patch_utils import pack_patches_to_canvases


def select_token_budget(frames, frame_ids, scores, groups, patch, block_size,
                        images_per_group, retain_ratio, good_mask, anchor_indices):
    p, b = int(patch), int(block_size)
    h, w = frames[0].shape[:2]
    hb, wb = h // p, w // p
    bh, bw = hb // b, wb // b
    blocks_per_frame = bh * bw
    unique_indices = list(dict.fromkeys(int(fid) for fid in frame_ids))
    dense_tokens = len(unique_indices) * blocks_per_frame
    target = int(math.floor(float(retain_ratio) * dense_tokens))
    masks = np.zeros((len(frames), bh, bw), dtype=bool)
    seen = set()
    anchors, candidates = [], []
    for group, local_anchor in zip(groups, anchor_indices):
        indices = []
        for i in range(group.start, group.end):
            if frame_ids[i] not in seen:
                indices.append(i)
                seen.add(frame_ids[i])
        if not indices:
            anchors.append(None)
            continue
        preferred = group.start + local_anchor
        anchor = preferred if preferred in indices else indices[0]
        if not good_mask[anchor]:
            anchor = next((i for i in indices if good_mask[i]), anchor)
        anchors.append(anchor)
        masks[anchor] = True
        candidates.extend(i for i in indices if i != anchor and good_mask[i])
    anchor_tokens = int(masks.sum())
    if target < anchor_tokens:
        raise ValueError(f"retain_ratio budget {target} is below {anchor_tokens} anchor tokens; "
                         "increase retain_ratio or use longer groups")
    values = np.stack([scores[i] for i in candidates]).reshape(-1) if candidates else np.empty(0)
    k = min(target - anchor_tokens, values.size)
    if k:
        if k < values.size:
            threshold = np.partition(values, values.size - k)[values.size - k]
            selected = np.flatnonzero(values > threshold)
            ties = np.flatnonzero(values == threshold)[:k - selected.size]
            selected = np.concatenate((selected, ties))
        else:
            selected = np.arange(values.size)
        candidate_masks = np.zeros(values.size, dtype=bool)
        candidate_masks[selected] = True
        masks[candidates] = candidate_masks.reshape(-1, bh, bw)
    valid_tokens = int(masks.sum())
    capacity = blocks_per_frame * int(images_per_group)
    padded_tokens = ((valid_tokens + capacity - 1) // capacity) * capacity
    patches = np.zeros((padded_tokens * b * b, p, p, 3), dtype=np.uint8)
    positions = np.full((padded_tokens * b * b, 3), -1, dtype=np.int32)
    cursor = 0
    records = []
    for group, anchor in zip(groups, anchors):
        group_tokens = int(masks[group.start:group.end].sum())
        records.append({"group_idx": group.group_idx, "group_start_idx": group.start,
                        "group_end_idx": group.end, "group_frame_count": group.frame_count,
                        "group_stop_reason": group.stop_reason, "group_readiness": group.readiness,
                        "anchor_frame_id": None if anchor is None else int(frame_ids[anchor]),
                        "selected_tokens": group_tokens, "selected_patches": group_tokens * b * b,
                        "retained_ratio": group_tokens / max(1, group.frame_count * blocks_per_frame)})
        for i in range(group.start, group.end):
            ys, xs = np.where(masks[i])
            if not ys.size:
                continue
            ph = (ys[:, None, None] * b + np.arange(b)[None, :, None])
            pw = (xs[:, None, None] * b + np.arange(b)[None, None, :])
            ph, pw = np.broadcast_arrays(ph, pw)
            ph, pw = ph.reshape(-1), pw.reshape(-1)
            source = frames[i].reshape(hb, p, wb, p, 3).transpose(0, 2, 1, 3, 4)
            end = cursor + len(ph)
            patches[cursor:end] = source[ph, pw, ..., ::-1]
            positions[cursor:end] = np.column_stack((np.full(len(ph), frame_ids[i]), ph, pw))
            cursor = end
    images, patch_positions, _ = pack_patches_to_canvases(patches, hb, wb, p, block_size=b)
    keep_masks = np.repeat(np.repeat(masks, b, axis=1), b, axis=2).astype(np.uint8)
    return images, patch_positions, positions, keep_masks, records, {
        "dense_visual_tokens": dense_tokens, "requested_visual_tokens": target,
        "retained_visual_tokens": valid_tokens, "anchor_visual_tokens": anchor_tokens,
        "retained_ratio": valid_tokens / dense_tokens, "padding_patches": (padded_tokens - valid_tokens) * b * b}
