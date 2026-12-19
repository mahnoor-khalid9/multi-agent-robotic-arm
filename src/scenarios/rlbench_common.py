"""Shared pieces of the tasks adapted from RLBench (James et al., RA-L 2020) to the frozen work cell.

Only the task objects change. The arm, gripper, table camera, lighting and kitchen room are those of
snack_kitchen (the ECE 620 study scene), imported, not copied. Each rlb_<task>.py module defines:
    build(difficulty, seed) -> Scenario     the scene (pure data; the registry finds it)
    requests(sc) -> list[str]               RLBench's own phrasings of the task, filled for this variation
    success(sc, truth, start, final) -> (bool, dict)
                                            RLBench's success condition, evaluated on the simulator's true poses
                                            (truth/start: {object id: {"position", "quat_wxyz"}}; final: the last
                                            "final_state" event, or None)
This module has no build(), so the registry does not list it as a scenario.
"""
from __future__ import annotations

from math import atan2, degrees

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from scenarios.core import Fixture, Light, Obj, Part, Placer, Region, Scenario
from scenarios.parts import tray
import scenarios.snack_kitchen as kitchen

# RLBench rlbench/const.py colours, same names and order.
COLORS = [("red", (1.0, 0.0, 0.0)), ("maroon", (0.5, 0.0, 0.0)), ("lime", (0.0, 1.0, 0.0)),
          ("green", (0.0, 0.5, 0.0)), ("blue", (0.0, 0.0, 1.0)), ("navy", (0.0, 0.0, 0.5)),
          ("yellow", (1.0, 1.0, 0.0)), ("cyan", (0.0, 1.0, 1.0)), ("magenta", (1.0, 0.0, 1.0)),
          ("silver", (0.75, 0.75, 0.75)), ("gray", (0.5, 0.5, 0.5)), ("orange", (1.0, 0.5, 0.0)),
          ("olive", (0.5, 0.5, 0.0)), ("purple", (0.5, 0.0, 0.5)), ("teal", (0.0, 0.5, 0.5)),
          ("azure", (0.0, 0.5, 1.0)), ("violet", (0.5, 0.0, 1.0)), ("rose", (1.0, 0.0, 0.5)),
          ("black", (0.0, 0.0, 0.0)), ("white", (1.0, 1.0, 1.0))]
# Compact cell (v2), as RLBench's: a 1.1 x 1.0 m table, everything in one area in front of the arm inside its reach,
# the camera 1.1 m from that area (v1 used snack_kitchen's 2.3 x 1.5 m island and a camera 1.7 m away).
TABLE = dict(kitchen.TABLE, centre=(0.0, 0.40), size=(1.10, 1.00))
TABLE_CAMERA = ((0.0, 1.10, 0.95), (0.0, 0.50, 0.0))
ITEMS_AREA = dict(centre=(0.20, 0.60), size=(0.40, 0.34))  # in front, right of centre
DEST_AREA = dict(centre=(-0.24, 0.60), size=(0.08, 0.08))  # in front, left of centre: jitter of a destination fixture
SOURCE_AREA = dict(centre=(0.22, 0.58), size=(0.08, 0.08))  # a fixture holding the task object (block, grill, pan)
REACH = (0.42, 0.85)  # m from the robot base: where items may spawn (snack_kitchen's band)


def facing(xy) -> float:
    """Yaw that turns a fixture's front (-y side) towards the robot base."""
    return degrees(atan2(xy[0], -xy[1]))


def ball_parts(name: str, diameter: float, color, material: str = "rubber", slices: int = 9, z0: float = 0.0) -> list:
    """A sphere approximated by stacked cylinders (a coloured mesh would keep its own material); all collide."""
    r, parts = diameter / 2, []
    for k in range(slices):
        z_lo, z_hi = -r + k * diameter / slices, -r + (k + 1) * diameter / slices
        zc = (z_lo + z_hi) / 2
        d = 2 * np.sqrt(max(r * r - zc * zc, (0.25 * r) ** 2))
        parts.append(Part("cylinder", (0.0, 0.0, z0 + r + zc), (d, d, diameter / slices), color, material=material,
                          name=f"{name}/slice{k}"))
    return parts


def open_cylinder(name: str, outer_d: float, height: float, color, wall: float = 0.004, base: float = 0.004,
                  segments: int = 14, material: str = "matte", z0: float = 0.0, top_d: float = 0.0,
                  bands: int = 1) -> list:
    """An open round container (cup, pan, net): a base disc and a ring of wall boxes, all colliding. top_d > 0: a
    tapered cup, outer_d at the base widening to top_d at the rim, its wall in `bands` stacked rings."""
    parts = [Part("cylinder", (0.0, 0.0, z0 + base / 2), (outer_d, outer_d, base), color, material=material,
                  name=f"{name}/base")]
    for b in range(bands):
        d = outer_d + ((top_d or outer_d) - outer_d) * (b + 0.5) / bands
        radial = d / 2 * np.cos(np.pi / segments) - wall / 2
        tangent = d * np.sin(np.pi / segments) + 0.001
        hb = height / bands
        for k in range(segments):
            a = 2 * np.pi * k / segments
            parts.append(Part("box", (radial * np.cos(a), radial * np.sin(a), z0 + hb * (b + 0.5)), (wall, tangent, hb),
                              color, yaw_deg=degrees(a), material=material, name=f"{name}/wall{b}_{k}"))
    return parts


def container(id: str, xy, size, rim: float, color, title: str, purpose: str, wall: float = 0.006):
    """An open box (bin, container, shoe box) facing the robot, and its receiving region. Same geometry as
    parts.tray, but matte: tray's plastic finish washes colours out under the work cell's top light."""
    yaw = facing(xy)
    fx = tray(id, (*xy, 0.0), yaw, size=size, rim=rim, color=color, wall=wall, category=id,
              description=f"{title} (open, {round(rim * 1000)} mm walls)")
    for p in fx.parts:
        p.material = "matte"
    region = Region(id, "bin", (*xy, 0.004), (size[0] - 2 * wall, size[1] - 2 * wall), yaw, title, purpose,
                    accepts="any")
    return fx, region


@lru_cache(maxsize=None)
def _rlb_sizes() -> dict:
    return json.loads((Path(__file__).resolve().parents[2] / "assets" / "rlbench" / "manifest.json").read_text())


def rlb_look(name: str, key: str, scale: float = 1.0, yaw: float = 0.0, at=(0.0, 0.0, 0.0)) -> list:
    """RLBench's own mesh (assets/rlbench/<task>/<shape>.usd, scripts/export_rlbench_meshes.py), the one part of its
    owner: what the cameras see is what collides. Mesh origin: centre of its footprint, on its lowest point."""
    size = tuple(float(v) * scale for v in _rlb_sizes()[f"rlbench/{key}"]["size_m"])
    return [Part("mesh", tuple(at), size, (0.7, 0.7, 0.7), yaw_deg=yaw, asset=f"rlbench/{key}", asset_scale=scale,
                 name=f"{name}/mesh")]


def rlb_rest(key: str, support: str) -> float:
    """Height (m) of a model's lowest point above its support model's lowest point, as RLBench places them (the meat
    on the grill's grate, the knife in its block, the lid on its pan)."""
    origin = lambda k: _rlb_sizes()[f"rlbench/{k}"]["world_origin_m"][2]
    return float(origin(key) - origin(support))


def layout() -> list:
    return []  # as snack_kitchen: no privileged region ids reach the agent


def item(id: str, category: str, x: float, y: float, yaw: float, parts, mass: float, name: str, role: str = "item",
         support: str = "table", z: float = 0.0, **attrs) -> Obj:
    """A graspable object; attributes are ground truth (never read by the agent)."""
    return Obj(id, category, (x, y, z), yaw, parts, mass, attributes={"name": name, "graspable": True, **attrs},
               role=role, support=support, friction=(0.9, 0.8))


def local(origin, yaw_deg: float, dx: float, dy: float) -> tuple:
    """World x, y of a point given in a fixture's frame."""
    a = np.radians(yaw_deg)
    return (float(origin[0] + np.cos(a) * dx - np.sin(a) * dy), float(origin[1] + np.sin(a) * dx + np.cos(a) * dy))


def _kitchen():
    """snack_kitchen's room with this cell's smaller table (its decor reads the module's TABLE)."""
    saved, kitchen.TABLE = kitchen.TABLE, TABLE
    try:
        return kitchen._kitchen()
    finally:
        kitchen.TABLE = saved


def jitter_xy(rng, area=DEST_AREA) -> tuple:
    return tuple(float(v) for v in np.asarray(area["centre"]) + (rng.random(2) - 0.5) * np.asarray(area["size"]))


def scatter(rng, fixtures, makers, area=ITEMS_AREA, clearance: float = 0.06, yaw_range=(0.0, 0.0)) -> list:
    """Place objects (make(x, y, yaw) -> Obj, largest first) in `area` without overlaps, within reach."""
    placer = Placer(rng, fixtures, clearance=clearance)
    out = []
    for make in makers:
        for _ in range(600):
            xy = np.asarray(area["centre"]) + (rng.random(2) - 0.5) * np.asarray(area["size"])
            if not REACH[0] <= np.hypot(*xy) <= REACH[1]:
                continue
            yaw = float(rng.uniform(*yaw_range)) if yaw_range[1] > yaw_range[0] else yaw_range[0]
            o = make(float(xy[0]), float(xy[1]), yaw)
            if placer.free(o):
                out.append(placer.add(o))
                break
        else:
            raise RuntimeError(f"could not place {make}")
    return out


def scene(id: str, title: str, version: str, difficulty: str, seed: int, description: str, fixtures, objects,
          regions, notes: dict) -> Scenario:
    """The scenario in snack_kitchen's work cell: same table, camera, lights and room."""
    notes = {"adapted_from": "RLBench (James et al., RA-L 2020)", "work_cell": "compact cell v2 (snack_kitchen room, 1.1 x 1.0 m table)",
             **notes}
    return Scenario(id, title, difficulty, seed, description=description, objects=objects, fixtures=fixtures,
                    decor=_kitchen(), regions=regions, notes=notes, version=version,
                    lights=[Light("rect", 1800.0, (1.0, 0.97, 0.91), pos=(0.0, 0.35, 2.30), size=(2.0, 1.5)),
                            Light("rect", 450.0, (1.0, 0.90, 0.76), pos=(0.6, -1.60, 0.65), size=(2.5, 0.2))],
                    view={"table": dict(TABLE), "eye": (3.2, 3.6, 2.40), "table_camera": TABLE_CAMERA,
                          "target": (0.0, -0.25, 0.05), "show_workspace_overlay": False})


# ----------------------------------------------------------------------------- success helpers (truth poses)
def pos(truth, oid) -> np.ndarray:
    return np.asarray(truth[oid]["position"], float)


def in_box(p, centre, size, yaw_deg, z_range=None) -> bool:
    a = np.radians(yaw_deg)
    local = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ (np.asarray(p[:2]) - np.asarray(centre[:2]))
    ok = bool(np.all(np.abs(local) <= np.asarray(size) / 2))
    return ok and (z_range is None or z_range[0] <= p[2] <= z_range[1])


def moved(truth, start, oid, tol: float = 0.03) -> bool:
    """RLBench does not check this; we add it: an object that must stay put moved more than tol (m)."""
    return start is not None and float(np.hypot(*(pos(truth, oid)[:2] - pos(start, oid)[:2]))) > tol


def gripper_empty(final) -> bool:
    """RLBench's NothingGrasped: no object touches a gripper body at the end (the simulator's contact log, when the
    scorer added it as "gripper_touches"); otherwise the robot's own final state."""
    if final is not None and final.get("gripper_touches") is not None:
        return not final["gripper_touches"]
    return final is not None and final.get("held_id") is None


def region(sc, rid) -> Region:
    return next(r for r in sc.regions if r.id == rid)


def obj(sc, oid) -> Obj:
    return next(o for o in sc.objects if o.id == oid)
