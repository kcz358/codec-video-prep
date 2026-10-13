import numpy as np
import pytest

from codec_selector.core.config import GroupSpec
from codec_selector.plugins.selectors.token_budget import select_token_budget
from codec_selector.plugins.scorers.motion_bitcost import motion_bitcost_block_scores


def test_global_budget_preserves_blocks_and_moves_tokens_to_action():
    frames = [np.full((64, 64, 3), i + 20, np.uint8) for i in range(9)]
    scores = [np.full((2, 2), 0.1 if i < 4 else 0.9, np.float32) for i in range(9)]
    groups = [GroupSpec(i, start, end, end - start, "fixed") for i, (start, end) in enumerate([(0, 4), (4, 8), (8, 9)])]
    images, dst, src, masks, records, budget = select_token_budget(
        frames, list(range(9)), scores, groups, 16, 2, 2, 0.5, [True] * 9, [0] * 3)
    assert budget["retained_visual_tokens"] == 18
    assert [r["selected_tokens"] for r in records] == [4, 10, 4]
    assert images.shape[0] % 2 == 0
    assert np.count_nonzero(src[:, 0] >= 0) == 18 * 4
    for position, source in zip(dst, src):
        ci, ph, pw = position
        block = images[ci, ph * 16:(ph + 1) * 16, pw * 16:(pw + 1) * 16]
        if source[0] < 0:
            assert not block.any()
        else:
            assert np.all(block == source[0] + 20)
    assert masks[-1].all()


def test_budget_rejects_anchor_overflow_and_deduplicates():
    frames = [np.full((32, 32, 3), 70, np.uint8)] * 4
    scores = [np.ones((1, 1), np.float32)] * 4
    groups = [GroupSpec(0, 0, 4, 4, "fixed")]
    with pytest.raises(ValueError, match="below"):
        select_token_budget(frames, [0, 1, 2, 3], scores, groups, 16, 2, 2, 0.1, [True] * 4, [0])
    result = select_token_budget(frames, [0, 0, 1, 1], scores, groups, 16, 2, 2, 1.0, [True] * 4, [0])
    src = result[2]
    valid = src[src[:, 0] >= 0]
    assert len(np.unique(valid, axis=0)) == len(valid) == 8
    assert result[-1]["retained_ratio"] == 1.0


def test_motion_scores_account_for_reference_distance():
    items = []
    for dt, dx in [(0.1, 2.0), (0.2, 4.0)]:
        motion = np.zeros((4, 4, 2, 4), np.float32)
        motion[..., 0, 0] = dx
        motion[..., 0, 2] = dt
        motion[..., 0, 3] = 1
        items.append({"mb_bit_cost": np.ones((2, 2)), "motion": motion, "source_hw": (32, 32)})
    scores, debug = motion_bitcost_block_scores(items, 32, 32, 16, 2, 30, "mb", 0.5, "none")
    np.testing.assert_allclose(scores[0], scores[1])
    assert debug["missing_reference_dt_cells"] == 0
