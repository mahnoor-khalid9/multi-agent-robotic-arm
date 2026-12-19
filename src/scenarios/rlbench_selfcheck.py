"""Self-check of every rlb_* task's success rule: False at the spawn poses, True for a hand-made solved state.
Run: PYTHONPATH=src python -m scenarios.rlbench_selfcheck  (pure data, no simulator)."""
from importlib import import_module

DONE = {"held_id": None}


def spawn(sc):
    return {o.id: {"position": list(o.pos), "quat_wxyz": [1, 0, 0, 0]} for o in sc.objects}


def at(truth, oid, x, y, z):
    truth[oid] = {"position": [x, y, z], "quat_wxyz": [1, 0, 0, 0]}


def solved(name, sc):
    t, R = spawn(sc), {r.id: r for r in sc.regions}
    if name == "rlb_put_rubbish_in_bin":
        at(t, "rubbish", *R["bin"].centre[:2], 0.004)
    elif name == "rlb_stack_blocks":
        c, p = sc.notes["target_color"], R["stack_pad"].centre
        for k in range(sc.notes["blocks_to_stack"]):
            at(t, f"{c}_block{k + 1}", p[0], p[1], 0.05 * k)
    elif name == "rlb_put_knife_on_chopping_board":
        at(t, "knife", *R["chopping_board"].centre)
    elif name.startswith("rlb_basketball_in_hoop"):  # v4 and the preserved v3
        at(t, "basketball", *R["hoop"].centre)
    elif name == "rlb_empty_container":
        r = R[f"{sc.notes['target_color']}_container"]
        for k, o in enumerate(sc.objects):
            at(t, o.id, r.centre[0] + 0.03 * (k - 1), r.centre[1], 0.004)
    elif name == "rlb_meat_off_grill":
        at(t, sc.notes["target_meat"], 0.30, 0.15, 0.0)
    elif name == "rlb_close_jar":
        j = t[f"{sc.notes['target_color']}_jar"]["position"]
        from scenarios.rlb_close_jar import JAR_H
        at(t, "lid", j[0], j[1], j[2] + JAR_H)
    elif name == "rlb_stack_cups":
        b = t[f"{sc.notes['target_color']}_cup"]["position"]
        for k, o in enumerate(o for o in sc.objects if o.role != "target"):
            at(t, o.id, b[0], b[1], b[2] + 0.004 + 0.07 * k)
    elif name == "rlb_put_shoes_in_box":
        r = R["shoe_box"]
        for k, o in enumerate(sc.objects):
            at(t, o.id, r.centre[0], r.centre[1] + 0.05 * (k - 0.5), 0.004)
    elif name == "rlb_take_lid_off_saucepan":
        at(t, "lid", 0.30, 0.15, 0.0)
    return t


def main() -> int:
    from scenarios import available, generate  # here: the registry imports this module
    bad = []
    for name in [n for n in available() if n.startswith("rlb_")]:
        mod = import_module(f"scenarios.{name}")
        for d in ("easy", "medium", "hard"):
            for seed in range(10):
                sc = generate(name, d, seed)
                start = spawn(sc)
                if mod.success(sc, start, start, DONE)[0]:
                    bad.append(f"{name} {d} {seed}: success at spawn")
                ok, why = mod.success(sc, solved(name, sc), start, DONE)
                if not ok:
                    bad.append(f"{name} {d} {seed}: solved state fails {why}")
                if "gripper_empty" in why and mod.success(sc, solved(name, sc), start, {"held_id": "x"})[0]:
                    bad.append(f"{name} {d} {seed}: passes while still holding")
                assert mod.requests(sc), name
    print("\n".join(bad[:20]) or "OK: every success rule is False at spawn and True when solved (10 tasks x 3 x 10)")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
