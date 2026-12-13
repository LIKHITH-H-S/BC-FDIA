"""Guide's group-membership rule: minimum coordinated group size = max(group_min, ceil(log_base K)).

Integer arithmetic for integer bases avoids floating-point errors such as log(125, 5) = 3.0000000000000004.
"""
from __future__ import annotations

import math

from ..config import CoordinationCfg


def min_group_size(k: int, cfg: CoordinationCfg) -> int:
    if k < 1:
        raise ValueError("K must be >= 1")
    if cfg.group_log_base == "e":
        m = math.ceil(math.log(k)) if k > 1 else 0
    else:
        base, m = int(cfg.group_log_base), 0
        while base ** m < k:
            m += 1
    return max(cfg.group_min, m)
