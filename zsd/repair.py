"""Local, timing-preserving repair of retarget glitches.  Only flagged windows change.

robot36: a retarget branch switch shows as >= min_joints joints jumping together within a few frames
         (a lone fast elbow beat is real dance and is left alone).  The window around the jump is
         replaced, for the jumping joints only, by a quintic Hermite bridge whose end positions and
         end velocities come from the untouched frames on both sides; the window grows until the
         bridge peak speed is <= max_speed.  Frame count and timing are unchanged.
smpl72 : see despike_smpl72.
"""

from __future__ import annotations

import numpy as np

from . import g1
from . import rotations as R


def find_jump_clusters(j, *, per_frame=0.25, min_joints=3, gap=3):
    """j (T,29) at 50 Hz -> list of (t0, t1): frames t0..t1 are the jump (diff index t = t -> t+1)."""
    d = np.abs(np.diff(j, axis=0))
    hot = np.flatnonzero((d > per_frame).sum(axis=1) >= min_joints)
    out = []
    for t in hot:
        if out and t - out[-1][1] <= gap:
            out[-1][1] = int(t)
        else:
            out.append([int(t), int(t)])
    return [tuple(c) for c in out]


def _hermite(x0, x1, v0, v1, n):
    """Quintic Hermite with zero end acceleration; returns x(1..n-1) for n segments.  v in units/frame."""
    u = np.arange(1, n) / float(n)
    u2, u3, u4, u5 = u**2, u**3, u**4, u**5
    h00 = 1 - 10*u3 + 15*u4 - 6*u5
    h10 = u - 6*u3 + 8*u4 - 3*u5
    h20 = 0.5*u2 - 1.5*u3 + 1.5*u4 - 0.5*u5
    h01 = 10*u3 - 15*u4 + 6*u5
    h11 = -4*u3 + 7*u4 - 3*u5
    h21 = 0.5*u3 - u4 + 0.5*u5
    return h00*x0 + h10*v0*n + h20*0.0 + h01*x1 + h11*v1*n + h21*0.0


def repair_robot_jumps(frames, *, fps=50.0, max_speed=12.0, per_frame=0.25, min_joints=3,
                       affect_rad=0.25, w_min=5, w_max=25):
    f = np.array(frames, dtype=np.float64, copy=True)
    j = f[:, 7:]
    report = []
    for t0, t1 in find_jump_clusters(j, per_frame=per_frame, min_joints=min_joints):
        jump = np.abs(j[t1 + 1] - j[t0])
        cols = np.flatnonzero(jump > affect_rad)
        done = None
        for w in range(w_min, w_max + 1):
            a, b = t0 - w, t1 + 1 + w
            if a < 1 or b > len(j) - 2:
                break
            n = b - a
            new = j.copy()
            for c in cols:
                v0 = j[a, c] - j[a - 1, c]
                v1 = j[b + 1, c] - j[b, c]
                new[a + 1:b, c] = _hermite(j[a, c], j[b, c], v0, v1, n)
            peak = float(np.abs(np.diff(new[a:b + 1][:, cols], axis=0)).max() * fps)
            lo, hi = g1.JOINT_LOWER[cols], g1.JOINT_UPPER[cols]
            inside = bool((new[a:b + 1][:, cols] >= lo - 1e-9).all() and (new[a:b + 1][:, cols] <= hi + 1e-9).all())
            if peak <= max_speed and inside:
                done = (a, b, new, peak)
                break
            done = done or None
        if done is None:
            report.append(dict(t0=t0, t1=t1, repaired=False, reason="no window met max_speed/limits"))
            continue
        a, b, new, peak = done
        before = float(np.abs(np.diff(j[a:b + 1][:, cols], axis=0)).max() * fps)
        j = new
        report.append(dict(t0=t0, t1=t1, repaired=True, window=(a, b), joints=[int(c) for c in cols],
                           peak_before=before, peak_after=peak))
    f[:, 7:] = j
    return f, report
