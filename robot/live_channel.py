"""Publish a committed scene manifest last, with independent instance masks."""
from io import BytesIO
import json
import time

import cv2
import numpy as np

from agent.live import _atomic_write


class SceneChannel:
    def __init__(self, channel):
        self.channel = channel

    def __getattr__(self, name):
        return getattr(self.channel, name)

    def perception(self, observation, stamp=None):
        try:
            self._publish(observation, stamp)
        except (OSError, ValueError, RuntimeError) as error:
            # The optional viewer must never interrupt manipulation control.
            print(f"[scene] live view publication skipped: {error}", flush=True)

    def _publish(self, observation, stamp=None):
        # Tools may attempt to publish preliminary or wrist observations. They
        # do not replace the committed table scene displayed by this channel.
        revision = getattr(observation, "scene_revision", None)
        if revision is None:
            return
        prefix = f"{observation.frame_id}_scene_{revision}"
        masks_file, labels_file, rgb_file = (prefix + suffix for suffix in ("_masks.npz", "_labels.png", "_rgb.png"))
        buffer = BytesIO()
        np.savez_compressed(buffer, **{str(k): m.astype(bool) for k, m in observation.marks.items()})
        _atomic_write(self.dir / masks_file, buffer.getvalue())
        labels = np.zeros(observation.rgb.shape[:2], np.uint16)
        records = {}
        for mark, mask in observation.marks.items():
            labels[mask & (labels == 0)] = mark
            records[str(mark)] = {"object_id": observation.object_ids[mark],
                                 "description": observation.descriptions.get(mark),
                                 "geometry": observation.measured[mark],
                                 "input_marks": observation.scene_lineage.get(mark, [mark])}
        for filename, pixels in ((labels_file, labels), (rgb_file, cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR))):
            ok, encoded = cv2.imencode(".png", pixels)
            if not ok:
                raise RuntimeError("Cannot encode committed scene image")
            _atomic_write(self.dir / filename, encoded.tobytes())
        payload = {"frame_id": observation.frame_id, "camera": observation.camera,
                   "scene_revision": revision, "time": stamp if stamp is not None else time.time(),
                   "marks": records, "masks_file": masks_file, "labels_file": labels_file, "rgb_file": rgb_file,
                   "unresolved": observation.scene_unresolved, "relations": observation.scene_relations}
        _atomic_write(self.dir / "perception.json", json.dumps(payload,
            default=lambda value: value.tolist() if hasattr(value, "tolist") else value.item(), allow_nan=False).encode())
