"""RLBench's own object meshes (their visual shapes, with colours and textures) -> USD, for the rlb_* scenes' LOOK only.

Stage 1 (an RLBench + PyRep + CoppeliaSim environment): every visual shape (visibility layer 1) of each task's .ttm -> npz + png
    python scripts/export_rlbench_meshes.py dump      # .ttm files from the installed rlbench package, or RLBENCH_TTM=<dir>
Stage 2 (pxr, this repo's .venv): npz -> assets/rlbench/<task>/<shape>.usd (key "rlbench/<task>/<shape>")
    .venv/bin/python scripts/export_rlbench_meshes.py usd

Each model is in world orientation as RLBench places it (z up, metres), origin at the centre of its footprint on its
lowest point; assets/rlbench/manifest.json lists every model's size. Source: RLBench (James et al., RA-L 2020).
Licence: RLBench's own licence (Imperial College, non-commercial research; no redistribution without permission), so
the exported meshes are not part of this repository: see THIRD_PARTY_LICENSES.md.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

TTM = Path(os.environ["RLBENCH_TTM"]) if "RLBENCH_TTM" in os.environ else None  # set in dump() from the rlbench package
OUT = Path(__file__).resolve().parents[1] / "assets" / "rlbench"
SUBSETS = {"basketball_in_hoop/basket_ball_hoop_visual": {"hoop_without_stand": [1, 2, 3, 4]}}  # parts by index
LYING = {"put_knife_on_chopping_board/knife_visual": "knife_lying"}  # turned 90 deg about y: long axis x, flat side down
TASKS = ["put_rubbish_in_bin", "stack_blocks", "put_knife_on_chopping_board", "basketball_in_hoop", "empty_container",
         "meat_off_grill", "close_jar", "stack_cups", "put_shoes_in_box", "take_lid_off_saucepan"]


def dump():
    global TTM
    if TTM is None:
        import rlbench
        TTM = Path(rlbench.__file__).resolve().parent / "task_ttms"
    from PIL import Image
    from pyrep import PyRep
    from pyrep.backend import sim
    from pyrep.objects.shape import Shape
    pr = PyRep()
    pr.launch(headless=True)
    for task in TASKS:
        base = pr.import_model(str(TTM / f"{task}.ttm"))
        for s in base.get_objects_in_tree(exclude_base=False):
            if not (isinstance(s, Shape) and sim.simGetObjectInt32Parameter(s.get_handle(), 10) & 1):
                continue
            M = np.asarray(s.get_matrix())  # shape frame -> world
            parts = []
            for i in range(64):
                try:
                    z = s.get_shape_viz(i)
                except Exception:
                    break
                if len(z.indices) == 0:
                    continue
                v = np.asarray(z.vertices, float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                part = dict(v=v, f=np.asarray(z.indices, int).reshape(-1, 3), color=np.asarray(z.colors[:3], float))
                tex = getattr(z, "texture", None)
                if tex is not None and np.size(tex) and getattr(z, "texture_coords", None) is not None and np.size(z.texture_coords):
                    d = OUT / task
                    d.mkdir(parents=True, exist_ok=True)
                    name = f"{s.get_name()}_{i}.png"
                    Image.fromarray(np.asarray(tex, np.uint8)).save(d / name)
                    part.update(uv=np.asarray(z.texture_coords, float).reshape(-1, 2), tex=name)
                parts.append(part)
            if parts:
                (OUT / task).mkdir(parents=True, exist_ok=True)
                np.save(OUT / task / f"{s.get_name()}.npy", np.array(parts, dtype=object), allow_pickle=True)
                print(task, s.get_name(), len(parts), "parts")
        base.remove()
    pr.shutdown()


def usd():
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    manifest = {}
    models = []
    for f in sorted(OUT.glob("*/*.npy")):
        parts = list(np.load(f, allow_pickle=True))
        models.append((f, parts))
        for name, idx in SUBSETS.get(f"{f.parent.name}/{f.stem}", {}).items():
            models.append((f.with_name(f"{name}.npy"), [parts[i] for i in idx]))
        if f"{f.parent.name}/{f.stem}" in LYING:
            turned = [dict(p, v=np.c_[p["v"][:, 2], p["v"][:, 1], -p["v"][:, 0]]) for p in parts]
            models.append((f.with_name(LYING[f"{f.parent.name}/{f.stem}"] + ".npy"), turned))
    for f, parts in models:
        allv = np.vstack([p["v"] for p in parts])
        lo, hi = allv.min(0), allv.max(0)
        origin = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        path = f.with_suffix(".usd")
        stage = Usd.Stage.CreateNew(str(path))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/model")
        stage.SetDefaultPrim(root.GetPrim())
        for k, p in enumerate(parts):
            m = UsdGeom.Mesh.Define(stage, f"/model/part{k}")
            m.CreatePointsAttr([Gf.Vec3f(*x) for x in (p["v"] - origin)])
            m.CreateFaceVertexCountsAttr([3] * len(p["f"]))
            m.CreateFaceVertexIndicesAttr(p["f"].ravel().tolist())
            m.CreateSubdivisionSchemeAttr("none")
            mat = UsdShade.Material.Define(stage, f"/model/mat{k}")
            sh = UsdShade.Shader.Define(stage, f"/model/mat{k}/surface")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            if "tex" in p and len(p["uv"]) == len(p["f"]) * 3:  # CoppeliaSim gives one uv per triangle corner
                pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
                pv.Set([Gf.Vec2f(uv[0], 1.0 - uv[1]) for uv in p["uv"]])  # CoppeliaSim rows run top-down; USD v=0 is the image bottom
                rd = UsdShade.Shader.Define(stage, f"/model/mat{k}/st")
                rd.CreateIdAttr("UsdPrimvarReader_float2")
                rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                tx = UsdShade.Shader.Define(stage, f"/model/mat{k}/tex")
                tx.CreateIdAttr("UsdUVTexture")
                tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{p['tex']}")
                for w in ("wrapS", "wrapT"):  # CoppeliaSim repeats textures; USD's default paints uv outside 0..1 black
                    tx.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
                tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
                tx.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*p["color"], 1.0))
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
            else:
                sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(p["color"] ** 2.2)))  # sRGB -> linear
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        stage.GetRootLayer().Save()
        manifest[f"rlbench/{f.parent.name}/{f.stem}"] = {"size_m": [round(float(x), 4) for x in hi - lo],
                                                         "world_origin_m": [round(float(x), 4) for x in origin]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(len(manifest), "models ->", OUT)


if __name__ == "__main__":
    {"dump": dump, "usd": usd}[sys.argv[1]]()
