"""Has the table changed since a picture was taken? A cheap depth and colour comparison, no model calls."""
import numpy as np


def scene_changed(before, after):
    if before.depth.shape != after.depth.shape or before.rgb.shape != after.rgb.shape:
        return True
    a, b = before.depth[::4, ::4], after.depth[::4, ::4]
    valid_a, valid_b = np.isfinite(a) & (a > 0), np.isfinite(b) & (b > 0)
    delta = np.zeros_like(a, dtype=float)
    np.subtract(a, b, out=delta, where=valid_a & valid_b)
    changed = (valid_a != valid_b) | ((valid_a & valid_b) & (np.abs(delta) > .008))
    if np.count_nonzero(changed) >= 8:
        return True
    rgb_delta = np.abs(before.rgb[::4, ::4].astype(np.int16) - after.rgb[::4, ::4].astype(np.int16)).mean(axis=2)
    return np.count_nonzero(rgb_delta > 30) >= max(16, rgb_delta.size * .0005)

