"""Construct the limited-history M5 panels used by the experiments."""
from __future__ import annotations

import copy
import numpy as np


def configured_panels(source, config):
    """Apply the specified, reproducible history-length design if present."""
    panels = copy.deepcopy(source)
    design = config.get("history_length_design")
    if design is None:
        return panels
    rng = np.random.default_rng(int(design.get("seed", 0)))
    balanced = bool(design.get("balanced", False))
    by_count = design.get("values_by_count")
    if by_count is None:
        by_count = {str(len(design.get("values", []))): design.get("values")}
    for count in sorted({len(panel["indices"]) for panel in panels}):
        lengths = np.asarray(by_count.get(str(count)), dtype=int)
        if lengths.ndim != 1 or len(lengths) != count or (lengths <= 0).any():
            raise ValueError(f"Need {count} positive history lengths for {count}-series panels")
        if lengths.max() > int(config.get("history_length_limit", 10**9)):
            raise ValueError("history length exceeds configured limit")
        if lengths.min() <= max(config["lags"]):
            raise ValueError("Every history length must exceed the largest candidate lag")
        members = [panel for panel in panels if len(panel["indices"]) == count]
        base = rng.permutation(lengths)
        shifts = []
        while len(shifts) < len(members):
            shifts.extend(rng.permutation(count).tolist())
        for position, panel in enumerate(members):
            panel["history_lengths"] = (np.roll(base, shifts[position]).tolist()
                                        if balanced else rng.permutation(lengths).tolist())
    return panels
