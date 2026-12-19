"""The central configuration: the robot's speeds and grip, the models and their settings. Paths are relative to
this file (the repository root).

The arm speeds below are the ones the robot uses. The library (src/) has its own slower defaults in control/robot.py and
control/skills.py; robot/library_hooks.py hands these values to the library's planner at start-up, so no library file
is changed. The robot's own limits are 122 to 166 deg/s for the three large joints; the library's safety check rejects
any faster motion.
"""
import math
import os
from pathlib import Path

# Joint moves: the speed is the peak joint speed (rad/s). The slowest large joint (J2) is limited to 122.5 deg/s.
EMPTY_JOINT_SPEED = math.radians(90.0)  # with the gripper empty: from HOME to above the object, and back to HOME
CARRY_JOINT_SPEED = math.radians(45.0)  # while an object is held: the carry (a soft grip; faster risks slip and sway)
LINE_SPEED = 0.15  # m/s at the peak of straight lines: down to the object, the lift, the retreat
LOWER_SPEED = 0.15  # m/s for the final lowering before the release

# The grip: the fingers close in one motion until they stall on the object, then close this much past the gap they
# felt. The finger drive is soft; 16 mm past contact is what holds a 0.2 kg object (8 mm let the fruit cup slip, measured).
GRIP_SQUEEZE_M = 0.016  # m closed further once the object is felt

# Contact and recovery. Normal tracking on the descend and the lowering stays below 1.1 deg (all runs of 2026-11-21);
# the lowering blocked by the basket wall reached 7.3 deg. A guarded move stops above this lag instead of pushing on.
GUARD_DEG = 3.0  # deg the joints may lag the plan on "descend to grasp" and "lower" before the move stops at contact
LIFT_CLEAR_M = 0.06  # m a held object's bottom is raised above what stands under it before it is carried again
RELEASE_DROP_M = 0.02  # m: "release here" opens the fingers only when the held object is at most this far above a surface
WALL_GAP_M = 0.010  # m a held object is kept from a container's inner walls (the library keeps 4 mm: a 213 mm box gripped near its
#                     top and tilted 2 deg hit the tray wall while lowering, 2026-11-22); best effort uses its 5 mm gap

# Gemma's sampling temperature for every call (0 = greedy: the same prompt always gives the same answer, so a retry
# after a failure repeats the failed answer word for word). Above 0 the model's own top_k 64 / top_p 0.95 also apply.
# V3_TEMPERATURE overrides it for one run (e.g. V3_TEMPERATURE=0 for the deterministic behaviour before 2026-11-22).
TEMPERATURE = float(os.environ.get("V3_TEMPERATURE", "0.3"))
# (The robot's own perception calls to Gemma, naming and checking objects, always use 0. The master's thinking budget,
# 1200 tokens, is V2_REASONING_TOKENS in launch.sh.)

# ---------------------------------------------------------------------------------------------------- the models
# The one place for the models and their settings; the files that load them read these values. The VLM_* settings can
# also be overridden for one run by an environment variable of the same name (e.g. VLM_QUANTIZATION=8bit ./launch.sh).
HERE = Path(__file__).resolve().parent

# Gemma, the vision-language model of every agent: a Hugging Face id. The local copy models/<name> is used when it is
# there (models/gemma-4-E2B-it, the smaller model used until 2026-10-26, is kept for comparison); otherwise the id.
GEMMA_MODEL = "google/gemma-4-E4B-it"
GEMMA_LOCAL_DIR = HERE / "models" / GEMMA_MODEL.split("/")[-1]
GEMMA_REVISION = "ee0ef6023621cff504d758262d4e04895a5af4a2"  # the Hub commit of the validated local copy (scripts/fetch_models.py)
VLM_QUANTIZATION = "4bit"     # "4bit" | "8bit" | "16bit" (bf16 E4B is 16 GB: too much beside Isaac Sim on 12 GB)
VLM_EMBEDDINGS_ON_CPU = True  # the per-layer embedding table in system RAM (saves ~5.6 GB GPU, no measured slowdown)
VLM_MAX_NEW_TOKENS = 1024     # answer length without thinking
VLM_THINKING = True           # Gemma 4 reasoning mode: better plans, slower
VLM_THINKING_TOKENS = 3072    # budget when thinking (reasoning + answer)
VLM_IMAGE_MAX_SIDE = 1280     # px: camera frames are downscaled to this first
VLM_IMAGE_TOKENS = 1120       # visual tokens per image: 70 | 140 | 280 | 560 | 1120 (1120 tells 30-40 px blocks apart)

# Perception. PERCEPTION="fusion": YOLO + Gemma inventory + Grounding DINO + SAM 2.1; "yolo": study-v1's YOLO alone.
# The environment variable PERCEPTION overrides it for one run.
PERCEPTION = "fusion"
YOLO_WEIGHTS = HERE / "weights" / "yolo11s_seg_r1.pt"  # YOLO11s-seg, class-agnostic instance masks
YOLO_WEIGHTS_SHA256 = "a5e6767f542af1abf52aa3f42d9143bb260a4ced49d8e87253c8f6d7178e79e2"  # our fine-tune, round 1
YOLO_IMAGE_SIZE = 1024
YOLO_CONFIDENCE = 0.25
GROUNDING_DINO = "IDEA-Research/grounding-dino-base"  # Hugging Face ids (downloaded to ~/.cache/huggingface)
GROUNDING_DINO_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"  # pinned Hub commits, as validated
SAM = "facebook/sam2.1-hiera-tiny"  # sam2.1-hiera-large ran out of memory beside Isaac Sim (12 GB GPU, 2026-12-16)
SAM_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
