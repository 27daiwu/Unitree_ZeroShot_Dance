"""Start / end of the stream: rebase and transitions.

The dance clip is cut from the middle of a video: frame 0 is already moving and the
last frame is far from a standing pose.  The document asks for a robot that is
standing still when a stream starts, so the stream gets explicit lead-in / lead-out.

* robot36: rebase (start at origin, heading 0 == the document's default frame), then
  quintic-smoothstep blend  DEFAULT_ROBOT_FRAME -> frame0  and  frame_last -> DEFAULT.
* smpl72 : no invented standing pose.  Default = static hold of first / last frame.
  Optional blend from / to the SMPL zero pose (UNCONFIRMED, see README).

A blend is position-continuous and zero-velocity at the default-pose end.  The velocity
step at the motion end of the blend is reported by validate.py, not hidden.
"""

from __future__ import annotations

import numpy as np

from . import rotations as R
from .spec import DEFAULT_ROBOT_FRAME, TELEOP_FPS


def smoothstep5(s):
    s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)
    return s * s * s * (s * (6.0 * s - 15.0) + 10.0)       # C2, zero vel/acc at both ends


def _n(seconds: float) -> int:
    return int(round(float(seconds) * TELEOP_FPS))


# ------------------------------------------------------------------ robot rebase
def yaw_of_quat_xyzw(q):
    return float(R.quat_to_rpy(np.asarray(q, dtype=np.float64))[2])


def rebase_robot36(frames, *, zero_heading=True, zero_xy=True):
    """Rigid change of the world frame: start xy -> (0,0) and start heading -> 0.  z, tilt and joints unchanged."""
    f = np.array(frames, dtype=np.float64, copy=True)
    if zero_xy:
        f[:, 0:2] -= f[0, 0:2]
    if zero_heading:
        yaw0 = float(R.quat_to_rpy(f[0, 3:7])[2])
        c, s = np.cos(-yaw0), np.sin(-yaw0)
        xy = f[:, 0:2].copy()
        f[:, 0] = c * xy[:, 0] - s * xy[:, 1]
        f[:, 1] = s * xy[:, 0] + c * xy[:, 1]
        qz = R.axis_angle_to_quat(np.array([0.0, 0.0, -yaw0]))
        f[:, 3:7] = R.canonical(R.multiply(np.broadcast_to(qz, (len(f), 4)), f[:, 3:7]))
    return f


# ------------------------------------------------------------------ transitions
def _blend36(a, b, n, v_end=None):
    """n frames strictly between a (excluded) and b (excluded) -> shape (n,36).

    v_end (36,), per-frame velocity of the motion at b: when given, position/joint dims use a quintic
    Hermite with p'(0)=p''(0)=0, p'(1)=v_end*(n+1), p''(1)=0, so there is no velocity step at b.
    The root quaternion (dims 3:7) always uses slerp with smoothstep (its rate is small).
    """
    u = (np.arange(1, n + 1)) / (n + 1.0)
    s = smoothstep5(u)[:, None]
    out = a[None, :] * (1 - s) + b[None, :] * s
    if v_end is not None:
        hv = (-4 * u**3 + 7 * u**4 - 3 * u**5)            # quintic Hermite basis for end velocity
        vt = np.asarray(v_end, dtype=np.float64) * (n + 1.0)
        base = out.copy()
        out = base + hv[:, None] * vt[None, :]
        # Joint dims 7:36: shrink the velocity term per joint until the blend stays inside the URDF
        # limits (k=0 is the plain smoothstep, always inside).  Residual velocity step is reported by the caller.
        from . import g1
        eps = 1e-9
        for dim in range(7, 36):
            lo, hi = g1.JOINT_LOWER[dim - 7], g1.JOINT_UPPER[dim - 7]
            def inside(k):
                x = base[:, dim] + k * hv * vt[dim]
                return bool((x >= lo - eps).all() and (x <= hi + eps).all())
            if inside(1.0):
                k = 1.0
            else:
                k_lo, k_hi = 0.0, 1.0
                for _ in range(30):
                    km = 0.5 * (k_lo + k_hi)
                    k_lo, k_hi = (km, k_hi) if inside(km) else (k_lo, km)
                k = k_lo
            out[:, dim] = base[:, dim] + k * hv * vt[dim]
    out[:, 3:7] = R.slerp(a[3:7][None, :], b[3:7][None, :], s)
    return out


def add_transitions_robot36(frames, *, hold_s=1.0, lead_s=2.0, tail_s=3.0):
    """[hold default][blend -> frame0][motion][blend -> default][hold default]."""
    f = np.asarray(frames, dtype=np.float64)
    d = np.array(DEFAULT_ROBOT_FRAME, dtype=np.float64)
    parts = [np.tile(d, (_n(hold_s), 1))]
    if _n(lead_s) > 0:
        v0 = f[1] - f[0]                                       # per-frame velocity of the dance start
        parts.append(_blend36(d, f[0], _n(lead_s), v_end=v0))
    parts.append(f)
    if _n(tail_s) > 0:
        parts.append(_blend36(f[-1], d, _n(tail_s)))
    parts.append(np.tile(d, (_n(hold_s), 1)))
    return np.concatenate([p for p in parts if len(p)], axis=0)


def _blend_aa(a, b, n):
    """Blend two (J*3) rotation-vector frames per joint with slerp."""
    j = len(a) // 3
    qa = R.axis_angle_to_quat(a.reshape(j, 3))
    qb = R.axis_angle_to_quat(b.reshape(j, 3))
    s = smoothstep5((np.arange(1, n + 1)) / (n + 1.0))
    q = R.slerp(qa[None], qb[None], s[:, None, None])
    return R.quat_to_axis_angle(q.reshape(-1, 4)).reshape(n, j * 3)


def add_transitions_smpl72(frames, *, hold_s=1.0, lead_s=0.0, tail_s=0.0, rest="hold"):
    """rest='hold'  : repeat first / last frame (no invented pose).
    rest='zero'  : blend from / to the SMPL zero pose, pelvis orientation kept from the motion (UNCONFIRMED)."""
    f = np.asarray(frames, dtype=np.float64)
    if rest not in ("hold", "zero"):
        raise ValueError(f"rest must be 'hold' or 'zero', got {rest!r}")
    if rest == "hold":
        return np.concatenate([np.tile(f[0], (_n(hold_s), 1)), f, np.tile(f[-1], (_n(hold_s), 1))], axis=0)
    z0 = np.zeros(72); z0[:3] = f[0, :3]
    z1 = np.zeros(72); z1[:3] = f[-1, :3]
    parts = [np.tile(z0, (_n(hold_s), 1))]
    if _n(lead_s) > 0:
        parts.append(_blend_aa(z0, f[0], _n(lead_s)))
    parts.append(f)
    if _n(tail_s) > 0:
        parts.append(_blend_aa(f[-1], z1, _n(tail_s)))
    parts.append(np.tile(z1, (_n(hold_s), 1)))
    return np.concatenate([p for p in parts if len(p)], axis=0)
