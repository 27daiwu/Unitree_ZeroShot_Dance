"""Quaternion / rotation-vector helpers (numpy, batched on the leading axis).

Conventions
-----------
* Quaternions are stored ``(..., 4)`` with an explicit order argument-free API:
  this module uses **xyzw** internally (``q[..., 3] == qw``) because that is the
  order the official ``_robot`` frame requires (``qx, qy, qz, qw``).  The
  ``*_wxyz`` helpers exist so that sources in the wxyz convention (IsaacLab /
  the PartyMimic motion npz) can be reordered without hand-written indexing.
* Rotation vectors (axis-angle) are ``axis * angle`` with ``angle`` in ``[0, pi]``,
  which is what the official ``_smpl_*`` frame carries.
* No function mutates its inputs.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------- wxyz <-> xyzw
def wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1) if q.ndim > 1 else np.array(
        [q[1], q[2], q[3], q[0]], dtype=np.float64)


def xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1) if q.ndim > 1 else np.array(
        [q[3], q[0], q[1], q[2]], dtype=np.float64)


def _reshape_last4(q):
    q = np.asarray(q, dtype=np.float64)
    return q, q.reshape(-1, 4)


# --------------------------------------------------------------------- basic algebra
def normalize(q, *, strict=False):
    """Unit-normalise.  ``strict`` raises instead of silently repairing."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if strict and np.any(np.abs(n - 1.0) > 1e-6):
        raise ValueError(f"not a unit quaternion: |q| in [{float(n.min()):.6f}, {float(n.max()):.6f}]")
    return q / np.maximum(n, EPS)


def multiply(a, b):
    """Hamilton product ``a * b`` (apply b first, then a)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def conjugate(q):
    q = np.asarray(q, dtype=np.float64)
    out = q.copy()
    out[..., 0:3] *= -1.0
    return out


def canonical(q):
    """Flip signs so consecutive quaternions stay on one hemisphere.

    ``q`` and ``-q`` are the same rotation, but a stream that flips sign makes
    finite-difference checks, blending and interpolation jump.  The first sample
    is only normalised (w >= 0 is *not* forced, so the original encoding of the
    source is preserved where possible).
    """
    q, flat = _reshape_last4(normalize(q))
    if len(flat) == 0:
        return q.reshape(q.shape)
    out = flat.copy()
    for i in range(1, len(out)):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] = -out[i]
    return out.reshape(q.shape)


def angle_between(a, b):
    """Rotation angle of ``a * conj(b)`` in radians (geodesic distance)."""
    # atan2 on the relative quaternion: arccos(dot) loses ~1e-8 rad near 0.
    rel = multiply(normalize(a), conjugate(normalize(b)))
    return 2.0 * np.arctan2(np.linalg.norm(rel[..., 0:3], axis=-1), np.abs(rel[..., 3]))


def slerp(q0, q1, t, *, shortest=True):
    """Spherical interpolation from ``q0`` to ``q1``; ``t`` broadcasts over the last axis."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)

    q0n = normalize(q0)
    q1n = normalize(q1)
    dot = np.sum(q0n * q1n, axis=-1, keepdims=True)
    if shortest:
        sign = np.where(dot < 0.0, -1.0, 1.0)
        q1n = q1n * sign
        dot = dot * sign
    dot = np.clip(dot, -1.0, 1.0)

    # linear fallback where the angle is tiny (avoids a 0/0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    small = sin_theta < 1e-6
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.maximum(sin_theta, EPS))
    w1 = np.where(small, t, np.sin(t * theta) / np.maximum(sin_theta, EPS))
    return normalize(w0 * q0n + w1 * q1n)


def interpolate(q0, q1, t, *, shortest=True):
    """Alias of :func:`slerp` (kept for readability at call sites)."""
    return slerp(q0, q1, t, shortest=shortest)


# --------------------------------------------------------------------- rotation vector
def quat_to_axis_angle(q):
    """xyzw unit quaternion -> rotation vector, angle in ``[0, pi]``."""
    q = normalize(q)
    # force w >= 0 so the angle lands in [0, pi] rather than [pi, 2pi).
    # NB: the flip is applied to q only -- returning vec * flip as well would
    # negate the rotation vector and yield the inverse rotation for w < 0.
    flip = np.where(q[..., 3:4] < 0.0, -1.0, 1.0)
    q = q * flip
    vec = q[..., 0:3]
    w = np.clip(q[..., 3], -1.0, 1.0)
    sin_half = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, w[..., None])
    # axis * angle ; for tiny angles sin_half/angle -> 1/2 so this stays stable
    scale = np.where(sin_half > EPS, angle / np.maximum(sin_half, EPS), 2.0)
    return vec * scale


def axis_angle_to_quat(rv):
    """Rotation vector -> xyzw unit quaternion."""
    rv = np.asarray(rv, dtype=np.float64)
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * angle
    small = angle < 1e-9
    # sin(half)/angle  ->  1/2  as angle -> 0
    scale = np.where(small, 0.5, np.sin(half) / np.maximum(angle, EPS))
    vec = rv * scale
    w = np.where(small, 1.0, np.cos(half))
    return normalize(np.concatenate([vec, w], axis=-1))


def axis_angle_to_matrix(rv):
    """Rotation vector -> (..., 3, 3) rotation matrix (Rodrigues)."""
    rv = np.asarray(rv, dtype=np.float64)
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    axis = rv / np.maximum(angle, EPS)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    K = np.stack([
        np.stack([zero, -z, y], axis=-1),
        np.stack([z, zero, -x], axis=-1),
        np.stack([-y, x, zero], axis=-1),
    ], axis=-2)
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + s * K + (1.0 - c) * (K @ K)


def matrix_to_quat(m):
    """(..., 3, 3) rotation matrix -> xyzw unit quaternion (Shepperd's method)."""
    m = np.asarray(m, dtype=np.float64)
    flat = m.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4), dtype=np.float64)
    for i, R in enumerate(flat):
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        out[i] = (x, y, z, w)
    return normalize(out).reshape(m.shape[:-2] + (4,))


def quat_to_matrix(q):
    return axis_angle_to_matrix(quat_to_axis_angle(q))


def quat_to_rpy(q):
    """xyzw -> roll, pitch, yaw (ZYX intrinsic), for reporting only."""
    R = quat_to_matrix(q)
    pitch = np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0))
    roll = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    yaw = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return np.stack([roll, pitch, yaw], axis=-1)


def quat_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(np.asarray(roll) / 2.0), np.sin(np.asarray(roll) / 2.0)
    cp, sp = np.cos(np.asarray(pitch) / 2.0), np.sin(np.asarray(pitch) / 2.0)
    cy, sy = np.cos(np.asarray(yaw) / 2.0), np.sin(np.asarray(yaw) / 2.0)
    return np.stack([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ], axis=-1)
