"""Source data -> official wire frames (50 Hz).

SMPL (72):  SMPL-X body track (22 joints, Z-up world, 30 Hz)
            -> slerp to 50 Hz -> pelvis rotated Z-up -> Y-up -> 24 joints (hands = 0) -> flat 72.
Robot (36): existing PartyMimic/GMR 50 Hz result (root pos, qx qy qz qw, 29 joints).
"""

from __future__ import annotations

import numpy as np

from . import resample as RS
from . import rotations as R
from .spec import ROBOT_JOINT_NAMES_URDF, TELEOP_FPS

# Fixed world change Z-up -> Y-up (det = +1).  Verified on the shuo_ai_ni track:
# up +Z -> +Y, facing -X -> +Z, left -Y -> +X (the canonical SMPL pose).
C_ZUP_TO_YUP = np.array([[0.0, -1.0, 0.0],
                         [0.0, 0.0, 1.0],
                         [-1.0, 0.0, 0.0]])


def load_sources(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ SMPL 72
def smpl_pelvis_zup_to_yup(root_orient_aa, C=C_ZUP_TO_YUP):
    """Global pelvis rotation vector (T,3): R_new = C @ R_old.  Joints 1..23 are parent-local: untouched."""
    Rm = R.axis_angle_to_matrix(np.asarray(root_orient_aa, dtype=np.float64))
    Rn = C @ Rm
    return R.quat_to_axis_angle(R.matrix_to_quat(Rn))


def build_smpl72(root_orient, pose_body, src_fps, *, zero_initial_yaw=False):
    """(T,3) + (T,63) at src_fps -> (M,72) at 50 Hz, document layout."""
    root_orient = np.asarray(root_orient, dtype=np.float64)
    pose_body = np.asarray(pose_body, dtype=np.float64)
    if root_orient.ndim != 2 or root_orient.shape[1] != 3 or pose_body.shape != (len(root_orient), 63):
        raise ValueError(f"bad SMPL shapes {root_orient.shape} {pose_body.shape}")
    aa22 = np.concatenate([root_orient[:, None, :], pose_body.reshape(-1, 21, 3)], axis=1)   # (T,22,3)
    aa22 = RS.resample_axis_angle(aa22, src_fps, TELEOP_FPS)                                   # (M,22,3)
    aa24 = np.concatenate([aa22, np.zeros((len(aa22), 2, 3))], axis=1)                         # + left/right hand = 0
    aa24[:, 0] = smpl_pelvis_zup_to_yup(aa24[:, 0])
    if zero_initial_yaw:                                  # UNCONFIRMED option (see README): remove start heading about +Y
        R0 = R.axis_angle_to_matrix(aa24[0, 0])
        fwd = R0 @ np.array([0.0, 0.0, 1.0])
        yaw = np.arctan2(fwd[0], fwd[2])
        c, s = np.cos(-yaw), np.sin(-yaw)
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        aa24[:, 0] = R.quat_to_axis_angle(R.matrix_to_quat(Ry @ R.axis_angle_to_matrix(aa24[:, 0])))
    return aa24.reshape(len(aa24), 72)


# ------------------------------------------------------------------ robot 36
def build_robot36(root_pos, root_quat_xyzw, joint_pos, src_fps):
    """Anything at src_fps -> (M,36) at 50 Hz; identity when src_fps == 50."""
    root_pos = np.asarray(root_pos, dtype=np.float64)
    q = np.asarray(root_quat_xyzw, dtype=np.float64)
    jp = np.asarray(joint_pos, dtype=np.float64)
    if not (len(root_pos) == len(q) == len(jp)) or jp.shape[1] != 29 or q.shape[1] != 4:
        raise ValueError(f"bad robot shapes {root_pos.shape} {q.shape} {jp.shape}")
    if abs(src_fps - TELEOP_FPS) < 1e-9:
        return np.concatenate([root_pos, R.canonical(q), jp], axis=1)
    return np.concatenate([RS.resample_linear(root_pos, src_fps), RS.resample_quat(q, src_fps),
                           RS.resample_linear(jp, src_fps)], axis=1)


def robot36_from_partymimic(src: dict):
    """Reuse the existing 50 Hz GMR result.  Joint order is checked by NAME, quaternion wxyz -> xyzw."""
    names = tuple(str(n) for n in src["pm_joint_names"])
    if names != ROBOT_JOINT_NAMES_URDF:
        raise ValueError("joint order of the source differs from the official frame order")
    q = R.wxyz_to_xyzw(src["pm_root_quat_wxyz"])
    return build_robot36(src["pm_root_pos"], q, src["pm_joint_pos"], float(src["pm_fps"]))


def robot36_from_gmr_raw(src: dict):
    """Independent path: raw 30 Hz GMR pickle content resampled by this project (cross-check only)."""
    return build_robot36(src["gmr_root_pos"], src["gmr_root_quat_xyzw"], src["gmr_dof_pos"], float(src["gmr_fps"]))
