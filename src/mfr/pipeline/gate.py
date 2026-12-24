"""Promotion gate: a new model must win overall and must not lose badly for any protected group."""
from dataclasses import dataclass

import numpy as np

from mfr.eval.frozen import paired_diff_ci


@dataclass
class Decision:
    promote: bool
    reasons: list[str]
    details: dict


def decide(new: dict[str, np.ndarray], old: dict[str, np.ndarray], overall: str = "overall",
           max_relative_loss: float = 0.05) -> Decision:
    """`new` and `old` hold per-customer metric values for the same customers, keyed by segment.

    Overall: the 95% interval of the paired difference must be above zero.
    Every other segment: the point estimate may not drop by more than max_relative_loss.
    """
    reasons, details = [], {}
    for seg in new:
        d = paired_diff_ci(new[seg], old[seg], n_boot=500)
        details[seg] = d
        if seg == overall:
            if d["lo"] <= 0:
                reasons.append(f"no clear win overall: {d['mean']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]")
        elif d["lift"]["mean"] < -max_relative_loss:
            reasons.append(f"{seg} drops {-d['lift']['mean']:.1%} (limit {max_relative_loss:.0%})")
    return Decision(not reasons, reasons, details)
