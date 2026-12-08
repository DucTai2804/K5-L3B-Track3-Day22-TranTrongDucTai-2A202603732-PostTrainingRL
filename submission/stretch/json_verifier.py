"""Bonus S3: Strict JSON verifier for `net_quantity` output."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


def _no_duplicate_keys_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Verify JSON completion containing integer `net_quantity` without duplicate keys or bools."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0

    try:
        parsed = json.loads(text.strip(), object_pairs_hook=_no_duplicate_keys_hook)
    except (json.JSONDecodeError, ValueError, TypeError):
        return 0.0

    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return 0.0

    val = parsed["net_quantity"]
    if isinstance(val, bool) or type(val) is not int:
        return 0.0

    return 1.0 if str(val) == answer else 0.0
