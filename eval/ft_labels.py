"""The fault-tree events of one trial (docs/ece620/fault_tree/fault_tree.md), decided from what the run recorded and
the simulator's true poses. eval/study.py calls label() right after each trial, so every trial's events are saved
before the next trial starts.

Inputs from the request's events.jsonl (written by recording/ and team/ during the run):
    measured_objects   the robot's ids, names and positions       truth_start / truth_release / truth   true poses
    outcome            every robot outcome                        ft (R1, W2, W_recovered, escalated)
    worker_action      the worker's action and its message's ids  master_message   the supervisor's messages and ids
    verification_verdict, depth_check                             question         questions to the user

Each event is 1 (happened), 0 (did not) or None (could not be decided from the records). Counts and opportunities
(how often it could have happened) go with them, for the conditional probabilities of the tree.
"""
import numpy as np

import report

EVENTS = ["S1", "S2", "S3", "W1", "W2", "P1", "V1", "R1", "R2", "C1", "I"]
EXTRA = ["V2", "W_recovered", "S2_question"]  # recorded, not in the tree: false alarm, recovered retry, needless question
# Words a correct name contains (evaluation only; the agents never see this). A name with none of them is a naming error.
SYNONYMS = {"milk": ["milk"], "water_bottle": ["water", "bottle"], "food_003_cracker_box": ["cheez", "cracker"],
            "coffee_mug": ["mug", "cup"], "apple": ["apple"], "food_008_pudding_box": ["jell", "pudding", "gelatin", "oreo"],
            "serving_tray": ["blue"], "storage_basket": ["beige", "tan", "brown", "wood", "basket"]}
NEAR_OBJECT_M, NEAR_REGION_M, MOVED_M = 0.08, 0.12, 0.03


def tree(e):
    """The top event from the basic events (None counts as 0)."""
    v = {k: bool(e.get(k)) for k in EVENTS}
    return int(v["I"] or v["S2"] or (v["R1"] and v["W2"] and v["S3"]) or (v["R2"] and ((v["V1"] and v["C1"]) or v["S3"]))
               or ((v["S1"] or v["W1"] or v["P1"]) and (v["V1"] or v["S3"])))


def identify(measured, truth, scene):
    """{robot id: true object name or region id}, by position (the robot's frame is the world frame)."""
    out = {}
    for oid, o in measured.items():
        if o.get("x_mm") is None:
            continue
        xy = np.array([o["x_mm"], o["y_mm"]]) / 1000
        name, d = min(((n, np.hypot(*(xy - p["position"][:2]))) for n, p in truth.items()), key=lambda x: x[1],
                      default=(None, 1e9))
        if d < NEAR_OBJECT_M:
            out[int(oid)] = name
            continue
        region, d = min(((r["id"], np.hypot(*(xy - np.array(r["centre"][:2])))) for r in scene["regions"]), key=lambda x: x[1])
        if d < NEAR_REGION_M:
            out[int(oid)] = region
    return out


def in_place(name, want, truth, scene):
    return report.where(name, truth, scene) == want and report.tilt_deg(truth[name]["quat_wxyz"]) <= report.UPRIGHT_DEG


def label(events, task, scene, status, timed_out=False, crashed=False):
    """Returns (events {name: 0 | 1 | None}, details {name: {count, opportunities}}, evidence [text])."""
    kinds = {}
    for e in events:
        kinds.setdefault(e["kind"], []).append(e)
    first = lambda k: (kinds.get(k) or [{}])[0]  # noqa: E731
    start, end = first("truth_start").get("objects"), (kinds.get("truth") or [{}])[-1].get("objects")
    measured = first("measured_objects").get("objects") or {}
    ft = kinds.get("ft", [])
    out, detail, evidence = {k: None for k in EVENTS + EXTRA}, {}, []
    out["I"] = int(bool(timed_out or crashed))
    count = lambda name: sum(1 for f in ft if f["event"] == name)  # noqa: E731
    out["R1"], out["W2"], out["W_recovered"] = int(count("R1") > 0), int(count("W2") > 0), count("W_recovered")
    detail["R1"], detail["W2"] = {"count": count("R1")}, {"count": count("W2"), "opportunities": count("R1")}
    if start is None or end is None:
        evidence.append("no true poses recorded: S1, S2, S3, W1, P1, V1, R2, C1 not decided")
        return out, detail, evidence

    # ids: every id the robot used, mapped with the true poses of that moment (an object can get a new id after a
    # release, when the robot loses its identity; its first mapping is kept)
    snapshots_by_time = [(-1.0, start)] + [(r["t"], r["objects"]) for r in kinds.get("truth_release", [])]
    ids = {}
    for m in kinds.get("measured_objects", []):
        # the true poses nearest in time (after a release the picture is taken just before the poses are logged)
        truth_then = min(snapshots_by_time, key=lambda snapshot: abs(snapshot[0] - m["t"]))[1]
        for oid, name in identify(m["objects"], truth_then, scene).items():
            ids.setdefault(oid, name)
    expect, regions = task["expect"], {r["id"] for r in scene["regions"]}
    goal_met = all(in_place(n, w, end, scene) for n, w in expect.items()) and not any(
        np.hypot(*(np.asarray(end[n]["position"][:2]) - start[n]["position"][:2])) > MOVED_M for n in task.get("keep_still", []))

    # P1: every requested object and destination found and named correctly
    wanted = set(expect) | {w for w in expect.values() if w in regions} | {w[3:] for w in expect.values() if w.startswith("on:")}
    names = {ids[int(oid)]: o["name"] for oid, o in measured.items() if int(oid) in ids}
    wrong = [w for w in wanted if w not in names or not any(s in names[w].lower() for s in SYNONYMS.get(w, [w]))]
    out["P1"] = int(bool(wrong))
    evidence += [f"P1: {w} named '{names.get(w, '(not found)')}'" for w in wrong]

    # W1: the worker's action names an object or destination its message did not (decided only when the message
    # named any object of that kind: an object to move, or a destination region)
    w1 = 0
    for a in kinds.get("worker_action", []):
        mentioned = set(a.get("message_ids", []))
        objects_named = {i for i in mentioned if ids.get(i) and ids[i] not in regions}
        regions_named = {i for i in mentioned if ids.get(i) in regions}
        if a["object_id"] is not None and objects_named and a["object_id"] not in mentioned:
            w1 = 1
            evidence.append(f"W1: worker moved #{a['object_id']}, its message named {sorted(mentioned)}")
        target = a.get("target_id")
        if target is not None and ids.get(target) in regions and regions_named and target not in mentioned:
            w1 = 1
            evidence.append(f"W1: worker's destination #{target}, its message named {sorted(mentioned)}")
    out["W1"] = w1

    # S1: a requested object the supervisor never sent, or a wrong move the worker made as it was told
    sent = {i for m in kinds.get("master_message", []) if m["to"] == "manipulation" for i in m.get("ids", [])}
    s1 = [n for n in expect if not in_place(n, expect[n], end, scene) and not any(ids.get(i) == n for i in sent)]
    for o in kinds.get("outcome", []):
        if o.get("action") != "move" or o.get("result") != "done":
            continue
        name, target = ids.get(o.get("object_id")), ids.get(o.get("target_id"))
        went = "table" if o.get("on_table") else target if target in regions else f"on:{target}"
        if name not in expect or went != expect[name]:
            if not out["W1"]:
                s1.append(f"{name} -> {went}")
    out["S1"] = int(bool(s1))
    evidence += [f"S1: {s}" for s in s1]

    # R2 and C1 after each release; V1 and V2 for each verdict, against the true poses at that moment
    snapshots = [("start", -1.0, start)] + [(r, r["t"], r["objects"]) for r in kinds.get("truth_release", [])]
    r2 = c1 = c1_opp = v1 = v1_opp = v2 = v2_opp = 0
    detected = 0
    for k, (r, t, truth) in enumerate(snapshots[1:], 1):
        name, target = ids.get(r.get("object_id")), ids.get(r.get("target_id"))
        want = "table" if r.get("on_table") else target if target in regions else f"on:{target}"
        wrong_place = name is not None and not in_place(name, want, truth, scene)
        before = snapshots[k - 1][2]
        pushed = [n for n in truth if n != name and n in before and
                  np.hypot(*(np.asarray(truth[n]["position"][:2]) - before[n]["position"][:2])) > MOVED_M]
        if wrong_place or pushed:
            r2 += 1
            evidence.append(f"R2: after releasing {name}: " + ("not at " + want if wrong_place else "") +
                            (f" pushed {pushed}" if pushed else ""))
        until = snapshots[k + 1][1] if k + 1 < len(snapshots) else float("inf")
        for c in kinds.get("depth_check", []):
            if t <= c["t"] < until and c.get("object_id") == r.get("object_id") and wrong_place:
                c1_opp += 1
                c1 += int(c.get("verdict") is True)
                detected += int(c.get("verdict") is False)
        for v in kinds.get("verification_verdict", []):
            n = ids.get(v.get("object_id"))
            if not (t <= v["t"] < until) or n not in expect:
                continue
            ok = in_place(n, expect[n], truth, scene)
            if ok:
                v2_opp += 1
                v2 += int(v["verdict"] == "not in place")
            else:
                v1_opp += 1
                v1 += int(v["verdict"] == "in place")
                detected += int(v["verdict"] == "not in place")
    out["R2"], out["C1"], out["V1"], out["V2"] = int(r2 > 0), int(c1 > 0), int(v1 > 0), v2
    detail.update(R2={"count": r2, "opportunities": len(snapshots) - 1}, C1={"count": c1, "opportunities": c1_opp},
                  V1={"count": v1, "opportunities": v1_opp}, V2={"count": v2, "opportunities": v2_opp})

    # S3: a problem reached the supervisor (escalated, or correctly detected) and was not put right by the end
    s3_opp = count("escalated") + detected
    out["S3"] = int(s3_opp > 0 and not goal_met)
    detail["S3"] = {"count": out["S3"], "opportunities": s3_opp}

    # S2: the final decision contradicts the last checks
    last = {}
    for c in sorted(kinds.get("verification_verdict", []) + kinds.get("depth_check", []), key=lambda c: c["t"]):
        n = ids.get(c.get("object_id"))
        if n in expect:
            last.setdefault(n, {})["verification" if "verdict" in c and isinstance(c["verdict"], str) else "depth"] = c["verdict"]
    agree = bool(last) and all(v.get("verification") == "in place" and v.get("depth") is True for v in last.values()) \
        and set(last) == set(expect)
    problem = any(v.get("verification") == "not in place" or v.get("depth") is False for v in last.values())
    out["S2"] = int((status == "COMPLETED" and problem) or (status != "COMPLETED" and goal_met and agree))
    releases = [r["t"] for r in kinds.get("truth_release", [])]
    out["S2_question"] = sum(1 for q in kinds.get("question", []) if releases and q["t"] > releases[-1] and agree and goal_met)
    if out["S2"]:
        evidence.append(f"S2: status {status}, goal met {goal_met}, last checks {last}")
    return out, detail, evidence
