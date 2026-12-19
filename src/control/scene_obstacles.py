"""Carve measured free space from collision envelopes with the captured depth."""

from itertools import product

import numpy as np

from control.collision import Box


_CORNERS = np.array(list(product((-1, 1), repeat=3)))
_CELL = .020
Z_CELL = .004  # vertical resolution of cells that hold a surface: a cell resting on a grate or tray floor
_DEPTH_BUFFER = .003


def observed_obstacles(box, frame, camera_pose, split_heights=(), *, cell_size=_CELL):
    """Keep any volume that is occupied, occluded or outside the image.

    Each pixel's ray is tested against the cell: a cell is free only if every
    ray through it returns a depth beyond the point where that ray leaves the
    cell (by _DEPTH_BUFFER). A depth point inside the cell, a missing return or
    a nearer surface keeps it. Cells are refined to cell_size across and
    Z_CELL in height, so the free space just above a measured surface is
    carved too (one corner-depth test per cell could never free a cell whose
    bottom face lies on the surface).
    Passing a retained box back in preserves its owner and limits refinement
    to that box, leaving all other scene obstacles intact.
    """
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("collision cell size must be finite and positive")
    depth = np.asarray(frame.depth)
    depth = np.where(np.isfinite(depth) & (depth > .05), depth, 0.)
    fx, fy, cx, cy = frame.K
    camera_R = camera_pose[:3, :3]
    axes = box.R.T @ camera_R
    origin = (box.centre - camera_pose[:3, 3]) @ camera_R
    start = -origin @ axes.T  # the camera centre in the box frame

    def cells(lo, hi):
        centre, half = (lo + hi) / 2, (hi - lo) / 2
        points = (_CORNERS * half + centre) @ axes + origin
        z = points[:, 2]
        if z.min() <= .05:
            return [(lo, hi)]
        pixels = points[:, :2] / z[:, None] * [fx, fy] + [cx, cy]
        u0, v0 = np.floor(pixels.min(axis=0)).astype(int)
        u1, v1 = np.ceil(pixels.max(axis=0)).astype(int) + 1
        if u0 >= 0 and v0 >= 0 and u1 <= depth.shape[1] and v1 <= depth.shape[0]:
            patch = depth[v0:v1, u0:u1]
            u, v = np.meshgrid(np.arange(u0, u1, dtype=float), np.arange(v0, v1, dtype=float))
            rays = np.stack(((u - cx) / fx, (v - cy) / fy, np.ones_like(u)), axis=-1) @ axes.T  # cell frame, per unit depth
            rays = np.where(np.abs(rays) < 1e-12, 1e-12, rays)
            t1, t2 = (lo - start) / rays, (hi - start) / rays
            enter, leave = np.minimum(t1, t2).max(axis=-1), np.maximum(t1, t2).min(axis=-1)
            through = leave > np.maximum(enter, 0.)
            if through.any():
                seen = patch[through]
                if np.all(seen > leave[through] + _DEPTH_BUFFER):
                    return []
                if np.all(seen <= enter[through] + _DEPTH_BUFFER):
                    return [(lo, hi)]
        if 2 * half.max() > cell_size:
            axis = int(np.argmax(half))
        elif 2 * half[2] > Z_CELL:
            axis = 2
        else:
            return [(lo, hi)]
        upper, lower = hi.copy(), lo.copy()
        upper[axis] = lower[axis] = centre[axis]
        left, right = cells(lo, upper), cells(lower, hi)
        if (len(left) == len(right) == 1 and np.array_equal(left[0], (lo, upper))
                and np.array_equal(right[0], (lower, hi))):
            return [(lo, hi)]
        return left + right

    planes = sorted({-box.half[2], box.half[2]} | {h - box.centre[2] for h in split_heights
                                                if abs(h - box.centre[2]) < box.half[2]})
    parts = []
    for low, high in zip(planes, planes[1:]):
        lo, hi = -box.half.copy(), box.half.copy()
        lo[2], hi[2] = low, high
        section = cells(lo, hi)
        # Coalesce adjacent retained cells within each height section. Keep
        # section boundaries so a floor-contact permission cannot include a wall.
        for axis in range(3):
            other_axes = [i for i in range(3) if i != axis]
            strips = {}
            for lower, upper in section:
                strips.setdefault((*lower[other_axes], *upper[other_axes]), []).append((lower, upper))
            section = []
            for strip in strips.values():
                for lower, upper in sorted(strip, key=lambda bounds: bounds[0][axis]):
                    if (section and np.array_equal(section[-1][0][other_axes], lower[other_axes])
                            and np.array_equal(section[-1][1][other_axes], upper[other_axes])
                            and section[-1][1][axis] == lower[axis]):
                        section[-1] = section[-1][0], upper
                    else:
                        section.append((lower, upper))
        parts.extend(section)
    return [Box(f"{box.name}/{i}", box.centre + box.R @ ((lo + hi) / 2), box.R,
                (hi - lo) / 2, owner=box.owner or box.name) for i, (lo, hi) in enumerate(parts)]
