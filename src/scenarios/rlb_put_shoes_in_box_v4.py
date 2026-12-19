"""Kept for its id (saved runs name it): the shoe scene, now identical to rlb_put_shoes_in_box. The mesh-derived box
sections it added (shoe_colliders_v4.json) are superseded: every RLBench mesh collides as it is seen."""

from scenarios.rlb_put_shoes_in_box import TABLE_CAMERA, build as original, layout, requests, success  # noqa: F401

ID = "rlb_put_shoes_in_box_v4"
VERSION = "4.1"


def build(difficulty, seed):
    scene = original(difficulty, seed)
    scene.id, scene.version = ID, VERSION
    return scene
