"""Strict offline validation of a wire-frame array.  FAIL = must not be sent;  WARN = look at it first."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import g1
from . import rotations as R
from .spec import (DEFAULT_ROBOT_FRAME, FRAME_ID_MAX, MODE_DIM, ROBOT_JOINT_NAMES, SMPL_JOINT_NAMES,
                   TELEOP_FPS)

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class Check:
    name: str
    status: str
    detail: str


@dataclass
class Report:
    mode: str
    checks: list = field(default_factory=list)

    def add(self, name, ok, detail, *, warn_only=False):
        self.checks.append(Check(name, PASS if ok else (WARN if warn_only else FAIL), detail))

    @property
    def ok(self):
        return all(c.status != FAIL for c in self.checks)

    def text(self):
        w = max(len(c.name) for c in self.checks)
        lines = [f"[{self.mode}] {'OK' if self.ok else 'FAILED'}"]
        lines += [f"  {c.status:4s} {c.name:<{w}s}  {c.detail}" for c in self.checks]
        return "\n".join(lines)

    def as_dict(self):
        return {"mode": self.mode, "ok": self.ok, "checks": [c.__dict__ for c in self.checks]}


def _events(mask, limit=6):
    idx = np.flatnonzero(mask)
    return f"{len(idx)} frame(s) {idx[:limit].tolist()}{'...' if len(idx) > limit else ''}"


def validate_frames(frames, mode, *, max_joint_speed=20.0, max_root_speed=3.0, seam_tol=1e-6):
    rep = Report(mode)
    f = np.asarray(frames, dtype=np.float64)
    dim = MODE_DIM[mode]
    rep.add("shape", f.ndim == 2 and f.shape[1] == dim, f"{f.shape}, expected (N,{dim})")
    if not rep.ok:
        return rep
    n = len(f)
    rep.add("finite", bool(np.isfinite(f).all()), "no NaN / Inf")
    if not rep.ok:
        return rep
    rep.add("frame_id_range", 0 < n <= FRAME_ID_MAX + 1, f"{n} frames = {n / TELEOP_FPS:.2f} s at {TELEOP_FPS} Hz")
    try:
        json.dumps({"name": "x", "frame_id": 0, "frame": f[0].tolist()}, allow_nan=False)
        rep.add("json_strict", True, "frame serialises with allow_nan=False")
    except ValueError as e:
        rep.add("json_strict", False, str(e))
    dt = 1.0 / TELEOP_FPS
    if mode == "robot":
        q = f[:, 3:7]
        nq = np.abs(np.linalg.norm(q, axis=1) - 1.0).max()
        rep.add("quat_unit", nq < 1e-6, f"max | |q|-1 | = {nq:.2e}")
        jp = f[:, 7:]
        lo, hi = g1.JOINT_LOWER, g1.JOINT_UPPER
        viol = np.maximum(lo - jp, jp - hi).max(axis=0)
        bad = [ROBOT_JOINT_NAMES[i] for i in np.flatnonzero(viol > 1e-6)]
        rep.add("joint_limits", not bad, "all 29 within URDF limits" if not bad else f"violations: {bad}")
        rep.add("root_z", 0.5 < f[:, 2].min() and f[:, 2].max() < 1.1,
                f"z in [{f[:, 2].min():.3f}, {f[:, 2].max():.3f}] m", warn_only=True)
        rep.add("quat_continuity", bool((np.sum(q[1:] * q[:-1], axis=1) >= 0).all()), "no sign flips between frames",
                warn_only=True)
        v = np.abs(np.diff(jp, axis=0)) / dt
        rep.add("joint_speed", v.max() <= max_joint_speed,
                f"max {v.max():.1f} rad/s (limit {max_joint_speed}); fast: {_events(v.max(axis=1) > max_joint_speed)}",
                warn_only=True)
        rs = np.linalg.norm(np.diff(f[:, :3], axis=0), axis=1) / dt
        rep.add("root_speed", rs.max() <= max_root_speed, f"max {rs.max():.2f} m/s", warn_only=True)
        d = np.array(DEFAULT_ROBOT_FRAME)
        e0, e1 = np.abs(f[0, 7:] - d[7:]).max(), np.abs(f[-1, 7:] - d[7:]).max()
        rep.add("seam_start", e0 < seam_tol, f"first frame vs standing pose: max joint diff {e0:.3f} rad", warn_only=True)
        rep.add("seam_end", e1 < seam_tol, f"last frame vs standing pose: max joint diff {e1:.3f} rad", warn_only=True)
    else:
        aa = f.reshape(n, 24, 3)
        ang = np.linalg.norm(aa, axis=2)
        rep.add("angle_range", ang.max() <= np.pi + 1e-6, f"max angle {ang.max():.3f} rad (<= pi)")
        rep.add("hands_zero", bool(np.abs(aa[:, 22:]).max() == 0.0), "left_hand / right_hand carry no rotation", warn_only=True)
        pel = R.axis_angle_to_matrix(aa[:, 0])
        up, fwd = pel @ np.array([0.0, 1.0, 0.0]), pel @ np.array([0.0, 0.0, 1.0])
        rep.add("yup_frame", up[:, 1].min() > 0.5,
                f"pelvis up.y min {up[:, 1].min():.2f}, facing mean {np.round(fwd.mean(0), 2).tolist()}")
        q = R.axis_angle_to_quat(aa[:, 1:].reshape(-1, 3)).reshape(n, 23, 4)
        step = R.angle_between(q[1:], q[:-1]) / dt
        worst = step.max(axis=1)
        rep.add("joint_speed", worst.max() <= max_joint_speed,
                f"max {worst.max():.1f} rad/s at {SMPL_JOINT_NAMES[1 + int(step.max(axis=0).argmax())]} "
                f"(limit {max_joint_speed}); fast: {_events(worst > max_joint_speed)}", warn_only=True)
        pstep = R.angle_between(R.axis_angle_to_quat(aa[1:, 0]), R.axis_angle_to_quat(aa[:-1, 0])) / dt
        rep.add("pelvis_speed", pstep.max() <= max_joint_speed, f"max {pstep.max():.1f} rad/s", warn_only=True)
    return rep
