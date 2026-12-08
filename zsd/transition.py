"""Stand -> dance -> stand with NO velocity step and the dance path untouched.

The clip is cut mid-dance (frame 0 already moves fast).  Instead of forcing a velocity-matched
blend through the joint limits, the first K and last K dance frames are played along their OWN
path with a smooth speed ramp (0 -> 1 at the start, 1 -> 0 at the end).  The path is unchanged
(so it stays inside the limits); only time is locally stretched, so everything between the two
eases keeps its original rhythm, shifted by the constant ease-in delay (K frames).

  [hold stand][blend stand->f0][ease-in f0..fK][middle][ease-out ..f(N-1)][blend ->stand][hold stand]
Blends use quintic smoothstep: zero velocity at both ends, and the eased segments start / end at
zero speed, so every junction is velocity-continuous.
"""

from __future__ import annotations

import numpy as np

from . import resample as RS  # noqa: F401  (kept for symmetry)
from . import rotations as R
from . import seam as S
from .spec import DEFAULT_ROBOT_FRAME


def ease_in_positions(K):
    """Source positions (0..K) for 2K output frames; speed ramps 0 -> 1 (smoothstep5)."""
    T = 2 * int(K)
    u = np.arange(T + 1) / float(T)
    r = S.smoothstep5(u)
    p = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]))])
    return p * (K / p[-1])


def _sample_robot(f, p):
    lo = np.minimum(np.floor(p).astype(int), len(f) - 2)
    fr = (p - lo)[:, None]
    out = f[lo] * (1 - fr) + f[lo + 1] * fr
    out[:, 3:7] = R.slerp(f[lo, 3:7], f[lo + 1, 3:7], fr)
    return out


def _sample_smpl(f, p):
    n = len(f)
    q = R.axis_angle_to_quat(f.reshape(n * 24, 3)).reshape(n, 24, 4)
    for k in range(24):
        q[:, k] = R.canonical(q[:, k])
    lo = np.minimum(np.floor(p).astype(int), n - 2)
    fr = (p - lo)[:, None, None]
    out = R.slerp(q[lo], q[lo + 1], fr)
    return R.quat_to_axis_angle(out.reshape(-1, 4)).reshape(len(p), 72)


def smpl_stand_pose(ref_frame, arm_down=1.25):
    """Relaxed SMPL stand: zero joints, arms lowered from the T-pose, pelvis = heading of ref_frame, upright.
    UNCONFIRMED (待确认): the document defines no SMPL standing pose."""
    z = np.zeros(72)
    M = R.axis_angle_to_matrix(np.asarray(ref_frame[:3], dtype=np.float64))
    fwd = M @ np.array([0.0, 0.0, 1.0])
    yaw = np.arctan2(fwd[0], fwd[2])
    z[:3] = [0.0, yaw, 0.0]
    z[16 * 3 + 2] = -arm_down          # left_shoulder  rotvec about +z
    z[17 * 3 + 2] = +arm_down          # right_shoulder
    return z


def _assemble(core, sample, blend, stand0, stand1, *, hold_s, lead_s, tail_s, ease_s):
    N = len(core)
    K = int(round(ease_s * 50))
    if K < 1 or N < 2 * K + 2:
        raise ValueError("clip too short for the requested ease")
    pin = ease_in_positions(K)
    pout = (N - 1) - pin[::-1]
    n = lambda s: int(round(s * 50))  # noqa: E731
    parts = [np.tile(stand0, (n(hold_s), 1))]
    if n(lead_s):
        parts.append(blend(stand0, core[0], n(lead_s)))
    parts.append(sample(core, pin[:-1]))              # f0 .. before fK
    parts.append(core[K:N - K])                       # fK .. f(N-1-K)
    parts.append(sample(core, pout[1:]))              # after f(N-1-K) .. f(N-1)
    if n(tail_s):
        parts.append(blend(core[-1], stand1, n(tail_s)))
    parts.append(np.tile(stand1, (n(hold_s), 1)))
    return np.concatenate([p for p in parts if len(p)], axis=0)


def robot36_with_stand(core, *, hold_s=1.0, lead_s=2.0, tail_s=3.0, ease_s=1.0):
    d = np.array(DEFAULT_ROBOT_FRAME, dtype=np.float64)
    return _assemble(np.asarray(core, dtype=np.float64), _sample_robot, S._blend36, d, d,
                     hold_s=hold_s, lead_s=lead_s, tail_s=tail_s, ease_s=ease_s)


def smpl72_with_stand(core, *, hold_s=1.0, lead_s=2.0, tail_s=3.0, ease_s=1.0, arm_down=1.25):
    core = np.asarray(core, dtype=np.float64)
    return _assemble(core, _sample_smpl, S._blend_aa, smpl_stand_pose(core[0], arm_down),
                     smpl_stand_pose(core[-1], arm_down),
                     hold_s=hold_s, lead_s=lead_s, tail_s=tail_s, ease_s=ease_s)


def despike_smpl72(frames, *, max_dev=0.4):
    """Replace a single-frame outlier joint (deviation from its neighbours' slerp midpoint > max_dev rad).
    Real fast moves are steps, not spikes, and are left alone.  Returns (frames, n_fixed)."""
    f = np.array(frames, dtype=np.float64, copy=True)
    n = len(f)
    q = R.axis_angle_to_quat(f[:, 3:].reshape(-1, 3)).reshape(n, 23, 4)
    for k in range(23):
        q[:, k] = R.canonical(q[:, k])
    mid = R.slerp(q[:-2], q[2:], 0.5)
    dev = R.angle_between(q[1:-1], mid)
    nb = R.angle_between(q[2:], q[:-2])
    bad = (dev > max_dev) & (nb < dev)                  # neighbours agree, the middle frame does not
    fixed = int(bad.sum())
    if fixed:
        t, k = np.nonzero(bad)
        aa = R.quat_to_axis_angle(mid[t, k])
        for i in range(len(t)):
            f[t[i] + 1, 3 + 3 * k[i]:6 + 3 * k[i]] = aa[i]
    return f, fixed
