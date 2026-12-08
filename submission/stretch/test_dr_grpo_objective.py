"""Tests with hand-calculated examples for Bonus S4 Dr. GRPO objective."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo_objective import dr_grpo_advantages, dr_grpo_loss


@pytest.mark.stretch
def test_dr_grpo_hand_calculated_advantages():
    # Hand calculation for rewards=[1, 0, 0, 1], G=4:
    # mean = 0.5 -> Dr. GRPO removes std division -> [0.5, -0.5, -0.5, 0.5]
    adv = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv == pytest.approx([0.5, -0.5, -0.5, 0.5])

    # Compare with standard GRPO (scale="group") which divides by sample_std + eps:
    grpo_adv, _ = group_advantages([1.0, 0.0, 0.0, 1.0], G=4, scale="group")
    assert abs(grpo_adv[0]) > abs(adv[0])


@pytest.mark.stretch
def test_dr_grpo_hand_calculated_loss():
    # Hand calculation for per_token=[[-1.0], [1.0, 1.0, 1.0]], mask=[[1], [1, 1, 1]], max_len=4:
    # Kept sum = -1.0 + 3.0 = 2.0; denominator = B * max_len = 2 * 4 = 8 -> 2.0 / 8 = 0.25.
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert dr_grpo_loss(tokens, mask, max_len=4) == pytest.approx(0.25)

    # Compare with GRPO (0.0) and DAPO (0.5) on the exact same batch:
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
