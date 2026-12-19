"""Evidence: does a fresh measurement show the moved object on its destination? Never uses simulator truth.

This geometric check runs after every release, next to the blind visual description of the verification worker.
It answers True (contained, on the right support height), False (centre outside the destination) or None (not
measurable: lost identity, missing support, unconfirmed footprint), with the reason.
"""
import numpy as np

REST_M = .012  # measured support height within this of the destination's surface (as for objects below)
MARK_RADIUS_M = .12  # the robot puts an object at most this far from a marked table place (placing.Placer)


def placement_evidence(eyes, object_id, support, mark=None, beside=None):
    """Check fresh measured support and footprint; never use simulator truth.

    This supplies geometric evidence alongside the visual worker, not an
    independent physical success label. Lost IDs and partial geometry stay
    unverified instead of borrowing the name of a nearby object.
    """
    if object_id not in eyes.objects or (support is not None and support not in eyes.objects):
        return None, "The moved object's identity or its support is missing in the fresh measurement; placement is unverified."
    marks = {oid: mark for mark, oid in eyes.view.object_ids.items()}
    if object_id not in marks or (support is not None and support not in marks):
        return None, "No fresh mask-to-object association is available; placement is unverified."
    g = eyes.view.measured[marks[object_id]]
    if not g.get("support_confident", False):
        return None, "The object's support surface is not confidently measured; placement is unverified."
    if support is None:
        return table_evidence(eyes, g, marks, mark, beside)
    base = eyes.view.measured[marks[support]]
    dimensions = [*g["centre"], *g["extents"], g["support_z"], *base["centre"], *base["extents"], base["top_z"]]
    if not np.isfinite(dimensions).all() or not base.get("support_confident", False):
        return None, "Object or destination geometry is incomplete; placement is unverified."
    angle = np.radians(base.get("yaw_deg") or 0.)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    offset = rotation.T @ (np.asarray(g["centre"][:2]) - base["centre"][:2])
    half = np.asarray(base["extents"][:2]) / 2
    if np.any(np.abs(offset) > half + .005):
        return False, "The object's measured centre is outside the destination. Visual claims cannot mark it complete."
    if base.get("yaw_deg") is None:
        return None, "The centre is over the destination, but the full footprint orientation is unconfirmed."
    if g.get("yaw_deg") is None:
        # Unknown-yaw objects use an isotropic envelope in the perception
        # geometry. Require that convention rather than inventing a yaw.
        if abs(g["extents"][0] - g["extents"][1]) > .001:
            return None, "The object's footprint orientation is unconfirmed."
        body = np.full(2, max(g["extents"]) / 2)
    else:
        relative = np.radians(g["yaw_deg"] - base["yaw_deg"])
        body = np.array([[abs(np.cos(relative)), abs(np.sin(relative))],
                         [abs(np.sin(relative)), abs(np.cos(relative))]]) @ (np.asarray(g["extents"][:2]) / 2)
    observed_outline = False
    if np.any(np.abs(offset) + body > half - .003):
        # A circular/rectangular collision envelope can include empty
        # corners around a curved mug. Use its fresh observed outline for
        # location evidence while keeping that larger collision envelope.
        polygon = np.asarray(g.get("observed_footprint", []), float)
        if (g.get("identity_evidence") != "executed_release_new_rgbd" or polygon.ndim != 2
                or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all()):
            return None, "The centre is over the destination, but full footprint containment is not confirmed."
        local = (polygon - np.asarray(base["centre"][:2])) @ rotation
        if np.any(np.abs(local) > half - .003):
            return None, "The fresh observed outline is not fully inside the destination."
        observed_outline = True
    floor = eyes.t._container_floor(base) if eyes.objects[support].get("hollow", 0) > 10 else base["top_z"]
    if abs(g["support_z"] - floor) > REST_M:
        return None, "The measured support height disagrees with the destination; placement is unverified."
    return True, ("Fresh RGB-D associates the object with the destination; its observed outline is contained and support height matches."
                  if observed_outline else "Fresh RGB-D associates the object with the destination, with contained footprint and matching support height.")


def table_evidence(eyes, g, marks, mark, beside):
    """The table itself as the destination, from the fresh measurement g (identity already associated): the gripper is
    open and empty (the library's release test), the object's measured support is the table plane, and the spatial
    constraint the robot was given holds: within MARK_RADIUS_M of the marked place, and by the object it was put
    beside (the library's next_to test on the two fresh footprints)."""
    t = eyes.t
    if t.held_object is not None or np.degrees(t.bridge.finger()) > t.OPEN_FINGER_DEG:
        return False, "The gripper is not confirmed open and empty; the release is not confirmed."
    if not np.isfinite([*g["centre"], g["support_z"]]).all():
        return None, "Object geometry is incomplete; placement is unverified."
    if abs(g["support_z"]) > REST_M:
        return False, f"Its measured support is {g['support_z'] * 1000:+.0f} mm from the table top: it does not stand on the table."
    found = [f"its measured support is the table top ({g['support_z'] * 1000:+.0f} mm)"]
    if mark is not None:
        off = float(np.hypot(*(np.asarray(g["centre"][:2]) - mark)))
        if off > MARK_RADIUS_M + REST_M:
            return False, f"It stands {off * 1000:.0f} mm from the marked place, farther than the robot puts it."
        found.append(f"{off * 1000:.0f} mm from the marked place")
    if beside is not None:
        name = f"{eyes.names.get(beside, 'object')} (#{beside})"
        if beside not in marks:
            return None, f"The {name} it was put beside is missing in the fresh measurement; placement is unverified."
        if not t.relation_holds(g, eyes.view.measured[marks[beside]], "next_to"):
            return False, f"It does not stand by the {name}: their footprints are more than {t.rel.relation_check_max_gap_m * 1000:.0f} mm apart."
        found.append(f"by the {name}")
    return True, "Fresh RGB-D: the gripper is open and empty, and " + ", ".join(found) + "."
