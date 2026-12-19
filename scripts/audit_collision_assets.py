"""Compare exported mesh surfaces with the authored primitive colliders."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scenarios import generate


def mesh_triangles(path):
    # The repo's RLBench exporter stores its own trusted part dictionaries.
    parts = np.load(path, allow_pickle=True)
    vertices = np.vstack([p["v"] for p in parts])
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    origin = np.r_[(lo[:2] + hi[:2]) / 2, lo[2]]
    return np.concatenate([p["v"][p["f"]] - origin for p in parts])


def slab_bounds(triangles, lo, hi):
    """Bound the mesh in each X slice, including faces crossing slice edges."""
    vertices = triangles.reshape(-1, 3)
    selected = vertices[(vertices[:, 0] >= lo) & (vertices[:, 0] <= hi)]
    a, b = triangles, np.roll(triangles, 1, axis=1)
    cuts = []
    for x in (lo, hi):
        crosses = (np.minimum(a[..., 0], b[..., 0]) < x) & (np.maximum(a[..., 0], b[..., 0]) > x)
        start, end = a[crosses], b[crosses]
        cuts.append(start + (end - start) * ((x - start[:, 0]) / (end[:, 0] - start[:, 0]))[:, None])
    points = np.vstack([selected, *cuts])
    return np.r_[lo, points[:, 1:].min(axis=0)], np.r_[hi, points[:, 1:].max(axis=0)]


def shoe_profiles():
    shoes = {}
    for name in ("shoe1", "shoe2"):
        path = ROOT / "assets" / "rlbench" / "put_shoes_in_box" / f"{name}_visual.npy"
        tris = mesh_triangles(path)
        limits = np.linspace(tris[..., 0].min(), tris[..., 0].max(), 9)
        bounds = [slab_bounds(tris, left, right) for left, right in zip(limits, limits[1:])]
        shoes[name] = {"mesh_sha256": sha256(path.read_bytes()).hexdigest(), "boxes": [
            {"centre": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist()} for lo, hi in bounds]}
    return shoes


def audit(scene_id):
    scene = generate(scene_id, "medium", 42)
    for item in [*scene.objects, *scene.fixtures]:
        solids = [p for p in item.parts if p.collide]
        for part in [p for p in item.parts if p.shape == "mesh"]:
            path = ROOT / "assets" / f"{part.asset}.npy"
            if not path.is_file() or part.asset.endswith("knife_lying"):
                continue
            pts = mesh_triangles(path).reshape(-1, 3)
            angle = np.radians(part.yaw_deg)
            c, s = np.cos(angle), np.sin(angle)
            pts = pts * part.asset_scale @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + part.pos
            distances = []
            for solid in solids:
                angle = np.radians(solid.yaw_deg)
                c, s = np.cos(angle), np.sin(angle)
                local = (pts - solid.pos) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                half = np.array(solid.size) / 2
                axes = np.abs(local) - half if solid.shape == "box" else np.column_stack(
                    [np.linalg.norm(local[:, :2], axis=1) - half[0], np.abs(local[:, 2]) - half[2]])
                distances.append(np.linalg.norm(np.maximum(axes, 0), axis=1))
            outside = np.min(distances, axis=0)
            print(json.dumps({"scene": scene_id, "part": item.id, "colliders": len(solids),
                              "visual_span_mm": (np.ptp(pts, axis=0) * 1000).round(1).tolist(),
                              "vertices_over_3mm_outside_pct": round(float((outside > .003).mean()) * 100, 1),
                              "max_outside_mm": round(float(outside.max()) * 1000, 1)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="*")
    parser.add_argument("--shoe-profiles", action="store_true", help="Print the mesh-derived v4 shoe collider recipe")
    args = parser.parse_args()
    for scene_id in args.scene:
        audit(scene_id)
    if args.shoe_profiles:
        print(json.dumps(shoe_profiles(), indent=2))
