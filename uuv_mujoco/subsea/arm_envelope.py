"""Conservative endpoint exclusion for the current four-axis arm assembly.

This guard is an estimated geometric boundary, not a trajectory collision planner.
Passive collisions and the original joint limits remain active.
"""
import math

MIN_FOLD = -2.0


def safe_target(angles):
    """Reject a finite four-axis endpoint near the observed hull interference."""
    try:
        values = tuple(float(value) for value in angles)
    except (TypeError, ValueError, OverflowError):
        return False
    return len(values) == 4 and all(math.isfinite(x) for x in values) and values[1] + values[2] >= MIN_FOLD
