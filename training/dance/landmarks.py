"""Shared human/robot landmarks. Left and right always mean the subject's own sides."""

import numpy as np

PAIRS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "toe", "index", "pinky")
NAMES = ("nose",) + tuple(f"{s}_{j}" for j in PAIRS for s in ("left", "right"))
MP_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 19, 20, 17, 18]
COCO_IDS = [0, *range(5, 17)]
# Virtual points with offsets in the indicated link frame, in metres.
ATTACH = [("torso_link", (0.066, 0.0, 0.424))]
for name in PAIRS:
    for side, s in (("left", 1), ("right", -1)):
        joint, p = {
            "shoulder": ("shoulder_roll", (0.0, 0.0, 0.0)),
            "elbow": ("elbow", (0.0, 0.0, 0.0)),
            "wrist": ("wrist_yaw", (0.0, 0.0, 0.0)),
            "hip": ("hip_pitch", (0.0, 0.0, 0.0)),
            "knee": ("knee", (0.0, 0.0, 0.0)),
            "ankle": ("ankle_pitch", (0.0, 0.0, 0.0)),
            "heel": ("ankle_roll", (-0.05, 0.0, -0.020)),
            "toe": ("ankle_roll", (0.12, 0.0, -0.020)),
            "index": ("wrist_yaw", (0.153, -s * 0.014, 0.024)),
            "pinky": ("wrist_yaw", (0.140, -s * 0.007, -0.032)),
        }[name]
        ATTACH.append((f"{side}_{joint}_link", p))
EDGES = [
    (1, 2),
    (1, 3),
    (3, 5),
    (2, 4),
    (4, 6),
    (1, 7),
    (2, 8),
    (7, 8),
    (7, 9),
    (9, 11),
    (8, 10),
    (10, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
    (5, 17),
    (6, 18),
    (5, 19),
    (6, 20),
]
# Bone direction features can transfer across very different body proportions.
BONES = [
    (8, 7),
    (2, 1),
    (7, 1),
    (8, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (7, 9),
    (8, 10),
    (9, 11),
    (10, 12),
    (13, 15),
    (14, 16),
    (5, 17),
    (6, 18),
    (5, 19),
    (6, 20),
    (19, 17),
    (20, 18),
]
START, END = np.array(BONES).T
MIRROR = [0] + [i + (1 if i % 2 else -1) for i in range(1, len(NAMES))]
