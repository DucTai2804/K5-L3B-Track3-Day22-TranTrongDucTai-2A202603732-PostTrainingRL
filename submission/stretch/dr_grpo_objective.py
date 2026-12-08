"""Bonus S4: Dr. GRPO objective variant (unnormalized group advantage + fixed max_len denominator)."""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO advantages: r_i - mean(group), without dividing by group std."""
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_int(G) or G <= 0 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards)")
    if not rewards:
        return []

    advantages: list[float] = []
    for i in range(0, len(rewards), G):
        group = [float(r) for r in rewards[i : i + G]]
        mean_g = sum(group) / G
        advantages.extend(r - mean_g for r in group)
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate masked token losses by dividing by (batch_size * max_len) to remove length bias."""
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len must be a positive int")
    if not per_token:
        return 0.0

    total = 0.0
    for pt_row, m_row in zip(per_token, mask):
        if len(pt_row) != len(m_row):
            raise ValueError("Row lengths must match")
        for val, m in zip(pt_row, m_row):
            if m == 1:
                total += float(val)
    return total / float(len(per_token) * max_len)
