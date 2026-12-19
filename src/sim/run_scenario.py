"""Live simulation of a TEST SCENE without changing the frozen default scene: fills sim.scene_objects.OBJECTS
(the dict the frozen sim/scene.py and sim/run_live.py read) before the frozen run_live starts, and finishes the
scene after the frozen setup_scene. Ground truth for every scenario object comes from run_live's own
/sim/ground_truth/objects publisher (evaluation only).

Every scene registered in scenarios/ (scenarios.available()):
  default      the frozen cube scene (its objects stay as the frozen sim/scene_objects.py defines them)
  procedural   scenarios/<name>.py build(difficulty, seed):  --scenario laboratory --difficulty medium --seed 42
  json         scenarios/scenes/<name>.json:                --scenario ap_occlusion

    python -m sim.run_scenario --scenario default [--headless]
    python -m sim.run_scenario --scenario ap_occlusion [--headless]
    python -m sim.run_scenario --scenario laboratory --difficulty hard --seed 7 [--headless]

Library scenes also write their ground-truth metadata to out/scenarios/live/<id>_<difficulty>_s<seed>.json
(for evaluation; the agent never reads it).
"""

from __future__ import annotations

import argparse
import os
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # the repository (this file is in src/<package>/)

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True)
ap.add_argument("--difficulty", default="easy", help="library scenes: easy | medium | hard")
ap.add_argument("--seed", type=int, default=0, help="library scenes: random seed (deterministic layout)")
ap.add_argument("--evaluation-setup", type=Path, help="evaluation-only initial object positions/rotations")
args, rest = ap.parse_known_args()
sys.path.insert(0, str(ROOT / "src"))
from scenarios import available, kind, scene_file, table_camera  # noqa: E402  (pure data)

KIND = kind(args.scenario)
# the scenario's table-camera mount, before anything imports control/robot.py (the agent gets the same via agent.sh)
os.environ["TABLE_CAMERA"] = table_camera(args.scenario)
if KIND is None:
    sys.exit(f"[run_scenario] unknown scenario {args.scenario!r}; available: {sorted(available())}")
LIBRARY = KIND == "procedural"
SPEC = json.loads(scene_file(args.scenario).read_text()) if KIND == "json" else {"objects": [], "name": args.scenario}
ASSETS = json.loads((ROOT / "data" / "assets" / "asset_dims.json").read_text()) if KIND == "json" else {}

import sim.scene_objects as so  # noqa: E402  (pure data; no Isaac import)

YCB = {}
SC = None
if KIND != "frozen":  # default: the frozen scene's own objects stay
    so.OBJECTS.clear()
if LIBRARY:
    from scenarios import generate
    from scenarios.build import install

    SC = generate(args.scenario, args.difficulty, args.seed)
    if args.evaluation_setup:
        from evaluation.fixtures import apply_setup
        SC = apply_setup(SC, json.loads(args.evaluation_setup.read_text()))
    install(SC)
    meta = ROOT / "out" / "scenarios" / "live" / f"{SC.id}_{SC.difficulty}_s{SC.seed}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(SC.metadata(), indent=1))
for o in SPEC["objects"]:
    if o["shape"] == "ycb":
        sx, sy_up, sz = ASSETS[o["asset"]]["size"]  # Axis_Aligned YCB: +Y is up
        YCB[o["name"]] = o
        # placeholder (replaced after setup_scene): the upright bounding box, so pure-data helpers stay valid
        so.OBJECTS[o["name"]] = so.SceneObject("scenario", "box", tuple(o["xy"]), (sx, sz, sy_up), (0.5, 0.5, 0.5),
                                               yaw_deg=o.get("yaw_deg", 0.0), mass_kg=0.2)
    else:
        so.OBJECTS[o["name"]] = so.SceneObject("scenario", o["shape"], tuple(o["xy"]), tuple(o["size"]), tuple(o["color"]),
                                               yaw_deg=o.get("yaw_deg", 0.0), mass_kg=o.get("mass_kg"), on=o.get("on"))

sys.argv = [sys.argv[0], *rest]  # run_live parses its own options (--headless, ...)
import sim.run_live as rl  # noqa: E402  (creates the SimulationApp)

_original_setup = rl.setup_scene
_contact_subscription = None


CONTACT_N = 0.05  # N: a robot body touches something when the contact force on it exceeds this


def report_robot_contacts(stage):
    """Evaluation only (the agent never reads it): every contact a robot or gripper body starts or ends is printed to
    the simulator log as "[contact] found|lost <sim s> <robot body> | <other>", other = /World/Objects/<name> or
    "fixture_or_table" (the rest of the body's net contact force). Read with PhysX's tensor contact view, which works
    with the GPU pipeline (the CPU contact report stays empty there: suppressReadback)."""
    global _contact_subscription
    from omni.physx import get_physx_interface
    from pxr import PhysxSchema, Usd, UsdPhysics
    from isaacsim.core.simulation_manager import SimulationManager
    roots = (rl.ROBOT_PATH, rl.GRIPPER_ROOT)
    bodies = [str(prim.GetPath()) for root in roots for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
              if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    objects = [str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Objects").GetChildren()
               if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    for path in bodies:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr().Set(0.0)
    print(f"[contact] reporting on {len(bodies)} robot and gripper bodies against {len(objects)} objects", flush=True)
    others = objects + ["fixture_or_table"]
    state = {"view": None, "touching": set(), "failed": False}

    def on_step(dt):
        if state["failed"] or dt <= 0:
            return
        try:
            if state["view"] is None:  # the physics view exists once the simulation runs
                sim_view = SimulationManager.get_physics_sim_view()
                if sim_view is None:
                    return
                state["view"] = sim_view.create_rigid_contact_view(bodies, filter_patterns=[objects] * len(bodies))
                print(f"[contact] view ready at sim {SimulationManager.get_simulation_time():.3f} s: "
                      f"{state['view'].sensor_count} bodies x {state['view'].filter_count} objects", flush=True)
            view = state["view"]
            host = lambda x: np.asarray(x.cpu() if hasattr(x, "cpu") else x.numpy())  # torch or warp
            net = host(view.get_net_contact_forces(dt)).reshape(len(bodies), 3)
            pairs = (host(view.get_contact_force_matrix(dt)).reshape(len(bodies), len(objects), 3)
                     if objects else np.zeros((len(bodies), 0, 3)))
        except Exception as error:  # evaluation output must never stop the simulation
            state["failed"] = True
            print(f"[contact] report unavailable: {error!r}", flush=True)
            return
        force = np.concatenate([np.linalg.norm(pairs, axis=2), np.linalg.norm(net - pairs.sum(axis=1), axis=1)[:, None]], 1)
        now = {(i, j) for i, j in zip(*np.nonzero(force > CONTACT_N))}
        t = SimulationManager.get_simulation_time()
        for event, changed in (("found", now - state["touching"]), ("lost", state["touching"] - now)):
            for i, j in sorted(changed):
                print(f"[contact] {event} {t:.3f} {bodies[i]} | {others[j]}", flush=True)
        state["touching"] = now

    _contact_subscription = get_physx_interface().subscribe_physics_step_events(on_step)


async def setup_with_meshes(*a, **k):
    await _original_setup(*a, **k)
    import isaacsim.core.experimental.utils.stage as stage_utils
    if SC is not None:
        from scenarios.build import populate
        p = populate(SC)
        print(f"[run_scenario] {SC.id} ({SC.difficulty}, seed {SC.seed}): {len(p['objects'])} objects, "
              f"{len(p['fixtures'])} fixtures, {len(p['decor'])} decor groups", flush=True)
        report_robot_contacts(stage_utils.get_current_stage())
        return
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    stage = stage_utils.get_current_stage()
    for name, o in YCB.items():
        info = ASSETS[o["asset"]]
        path = f"/World/Objects/{name}"
        stage.RemovePrim(path)
        sx, sy_up, sz = info["size"]
        yaw = np.radians(o.get("yaw_deg", 0.0))
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # +90 deg about x: the asset's +Y up -> world +Z
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = Rz @ Rx, [o["xy"][0], o["xy"][1], sy_up / 2 + 0.002]
        root = UsdGeom.Xform.Define(stage, path)
        root.AddTransformOp().Set(Gf.Matrix4d(*M.T.ravel()))
        inner = UsdGeom.Xform.Define(stage, f"{path}/asset")
        inner.AddTranslateOp().Set(Gf.Vec3d(*[-float(c) for c in info["centre"]]))
        inner.GetPrim().GetReferences().AddReference(str(ROOT / info["file"]))
        from pxr import Usd
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("convexHull")
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr().Set(0.2)
        PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
    print(f"[run_scenario] scene {SPEC['name']}: {len(so.OBJECTS)} objects ({len(YCB)} YCB meshes)", flush=True)
    report_robot_contacts(stage)


rl.setup_scene = setup_with_meshes

if __name__ == "__main__":
    try:
        rl.main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        rl.simulation_app.close()
