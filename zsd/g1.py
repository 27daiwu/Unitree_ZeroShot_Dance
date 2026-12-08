"""Unitree G1 29-DoF hardware facts (NOT part of the teleop document).

Source: PartyMimic data/g1_description/g1_29dof_rev_1_0.urdf (revolute <limit lower/upper>).
Order == spec.ROBOT_JOINT_NAMES (document order, which equals the URDF/SDK order here).
"""

from __future__ import annotations

import numpy as np

from .spec import ROBOT_JOINT_NAMES

_LIMITS = {
    "left_hip_pitch": (-2.5307, 2.8798), "left_hip_roll": (-0.5236, 2.9671), "left_hip_yaw": (-2.7576, 2.7576),
    "left_knee": (-0.0873, 2.8798), "left_ankle_pitch": (-0.8727, 0.5236), "left_ankle_roll": (-0.2618, 0.2618),
    "right_hip_pitch": (-2.5307, 2.8798), "right_hip_roll": (-2.9671, 0.5236), "right_hip_yaw": (-2.7576, 2.7576),
    "right_knee": (-0.0873, 2.8798), "right_ankle_pitch": (-0.8727, 0.5236), "right_ankle_roll": (-0.2618, 0.2618),
    "waist_yaw": (-2.6180, 2.6180), "waist_roll": (-0.5200, 0.5200), "waist_pitch": (-0.5200, 0.5200),
    "left_shoulder_pitch": (-3.0892, 2.6704), "left_shoulder_roll": (-1.5882, 2.2515), "left_shoulder_yaw": (-2.6180, 2.6180),
    "left_elbow": (-1.0472, 2.0944), "left_wrist_roll": (-1.9722, 1.9722), "left_wrist_pitch": (-1.6144, 1.6144),
    "left_wrist_yaw": (-1.6144, 1.6144),
    "right_shoulder_pitch": (-3.0892, 2.6704), "right_shoulder_roll": (-2.2515, 1.5882), "right_shoulder_yaw": (-2.6180, 2.6180),
    "right_elbow": (-1.0472, 2.0944), "right_wrist_roll": (-1.9722, 1.9722), "right_wrist_pitch": (-1.6144, 1.6144),
    "right_wrist_yaw": (-1.6144, 1.6144),
}
assert tuple(_LIMITS) == ROBOT_JOINT_NAMES, "limit table order must equal the document joint order"

JOINT_LOWER = np.array([_LIMITS[n][0] for n in ROBOT_JOINT_NAMES])
JOINT_UPPER = np.array([_LIMITS[n][1] for n in ROBOT_JOINT_NAMES])
