"""Resample motion streams to the 50 Hz rate required by the robot.

* vectors (positions, joint angles): linear interpolation
* quaternions (xyzw): slerp on the shortest arc
* axis-angle joints (T, J, 3): converted to quaternions, slerped, converted back

The output covers [0, (N-1)/src_fps] only -- the last source frame is never
extrapolated.  n_out = floor((N-1)/src_fps*dst_fps + eps) + 1.
"""

from __future__ import annotations

import numpy as np

from . import rotations as R
from .spec import TELEOP_FPS


def target_times(n_src: int, src_fps: float, dst_fps: float = TELEOP_FPS):
    """Return (frame index lo, hi, fraction) arrays for each output frame."""
    if n_src < 2:
        raise ValueError("need at least 2 source frames to resample")
    duration = (n_src - 1) / float(src_fps)
    n_out = int(np.floor(duration * dst_fps + 1e-6)) + 1
    pos = np.arange(n_out) * (float(src_fps) / float(dst_fps))   # in source-frame units
    pos = np.minimum(pos, n_src - 1)
    lo = np.minimum(np.floor(pos).astype(int), n_src - 2)
    frac = pos - lo
    return lo, lo + 1, frac


def resample_linear(x, src_fps: float, dst_fps: float = TELEOP_FPS):
    x = np.asarray(x, dtype=np.float64)
    lo, hi, f = target_times(len(x), src_fps, dst_fps)
    f = f.reshape((-1,) + (1,) * (x.ndim - 1))
    return x[lo] * (1.0 - f) + x[hi] * f


def resample_quat(q, src_fps: float, dst_fps: float = TELEOP_FPS):
    """q: (N, 4) xyzw."""
    q = R.canonical(np.asarray(q, dtype=np.float64))
    lo, hi, f = target_times(len(q), src_fps, dst_fps)
    return R.slerp(q[lo], q[hi], f[:, None])


def resample_axis_angle(aa, src_fps: float, dst_fps: float = TELEOP_FPS):
    """aa: (N, J, 3) rotation vectors -> (M, J, 3), each joint slerped independently."""
    aa = np.asarray(aa, dtype=np.float64)
    n, j, _ = aa.shape
    q = R.axis_angle_to_quat(aa.reshape(-1, 3)).reshape(n, j, 4)
    for k in range(j):                       # keep each joint on one hemisphere over time
        q[:, k] = R.canonical(q[:, k])
    lo, hi, f = target_times(n, src_fps, dst_fps)
    out = R.slerp(q[lo], q[hi], f[:, None, None])
    return R.quat_to_axis_angle(out.reshape(-1, 4)).reshape(len(lo), j, 3)
