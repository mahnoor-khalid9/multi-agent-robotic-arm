"""The cheap scene-change check used before executing a plan and before reusing a scene."""
from types import SimpleNamespace

import numpy as np

from robot.scene_change import scene_changed


def frame(depth, rgb=None):
    return SimpleNamespace(depth=depth, rgb=np.zeros((*depth.shape, 3), np.uint8) if rgb is None else rgb)


def test_same_table_is_unchanged():
    depth = np.full((120, 160), 0.9)
    assert not scene_changed(frame(depth), frame(depth.copy()))


def test_an_object_put_down_is_a_change():
    before = np.full((120, 160), 0.9)
    after = before.copy()
    after[40:80, 40:80] = 0.8  # 100 mm closer to the camera
    assert scene_changed(frame(before), frame(after))


def test_depth_noise_is_not_a_change():
    before = np.full((120, 160), 0.9)
    after = before + np.random.default_rng(0).normal(0, 0.001, before.shape)
    assert not scene_changed(frame(before), frame(after))
