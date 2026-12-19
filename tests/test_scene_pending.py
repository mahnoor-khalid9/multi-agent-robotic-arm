"""A new observation awaiting its confirming capture is an obstacle, not a stop; identity conflicts still stop."""
import numpy as np

from robot.scene_estimator import SceneEstimator

G = {"centre": [-.36, .63, .149], "extents": [.137, .047], "height": .076, "yaw_deg": 10.0, "top_z": .187}


def test_pending_observation_is_an_obstacle_not_a_stop():
    s = SceneEstimator()
    s.unresolved = [{"marks": [7], "geometry": G, "pending": True, "reason": "new observation [7] awaits a distinct confirming capture"}]
    assert s.problem() is None
    (box,) = s.prediction_boxes()
    assert box.name == "scene_unconfirmed_0" and np.allclose(box.half, [.0685, .0235, .038]) and np.allclose(box.centre, G["centre"])


def test_identity_conflict_still_stops():
    s = SceneEstimator()
    s.unresolved = [{"marks": [3], "geometry": G, "reason": "observation [3] conflicts with existing identities [2]"}]
    assert "conflicts" in s.problem()
