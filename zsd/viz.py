"""Offline visualisation (matplotlib, Agg backend). No network, no robot.

plot_stream(frames, mode, out_png, seam_frames=None) writes one overview PNG:
  robot : root xyz, root rpy, 29 joint angles (heat map, normalised by URDF limits), joint speed
  smpl  : pelvis rotation vector, 23 joint rotation angles (heat map), joint angular speed
Vertical lines mark the lead-in / lead-out seams when seam_frames=(a, b) is given.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import g1  # noqa: E402
from . import rotations as R  # noqa: E402
from .spec import ROBOT_JOINT_NAMES, SMPL_JOINT_NAMES, TELEOP_FPS  # noqa: E402


def _seams(ax, seam_frames):
    if seam_frames:
        for s in seam_frames:
            ax.axvline(s / TELEOP_FPS, color="k", ls=":", lw=0.8)


def plot_stream(frames, mode, out_png, seam_frames=None, title=None):
    f = np.asarray(frames, dtype=np.float64)
    n = len(f)
    t = np.arange(n) / TELEOP_FPS
    fig, axs = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    dt = 1.0 / TELEOP_FPS
    if mode == "robot":
        axs[0].plot(t, f[:, 0:3]); axs[0].legend(["x", "y", "z"], ncol=3, loc="upper right"); axs[0].set_ylabel("root pos [m]")
        axs[1].plot(t, np.degrees(R.quat_to_rpy(f[:, 3:7]))); axs[1].legend(["roll", "pitch", "yaw"], ncol=3, loc="upper right")
        axs[1].set_ylabel("root rpy [deg]")
        jp = f[:, 7:]
        norm = (jp - g1.JOINT_LOWER) / (g1.JOINT_UPPER - g1.JOINT_LOWER)
        im = axs[2].imshow(norm.T, aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=[0, t[-1], 29, 0])
        axs[2].set_yticks(np.arange(29) + 0.5); axs[2].set_yticklabels(ROBOT_JOINT_NAMES, fontsize=5)
        axs[2].set_ylabel("joint, 0..1 = limit range")
        sp = np.abs(np.diff(jp, axis=0)) / dt
        axs[3].plot(t[1:], sp.max(axis=1)); axs[3].axhline(20, color="r", ls="--", lw=0.8)
        axs[3].set_ylabel("max joint speed [rad/s]")
    else:
        aa = f.reshape(n, 24, 3)
        axs[0].plot(t, aa[:, 0]); axs[0].legend(["x", "y", "z"], ncol=3, loc="upper right")
        axs[0].set_ylabel("pelvis rotvec [rad] (Y-up)")
        up = R.axis_angle_to_matrix(aa[:, 0]) @ np.array([0.0, 1.0, 0.0])
        axs[1].plot(t, up); axs[1].legend(["up.x", "up.y", "up.z"], ncol=3, loc="upper right"); axs[1].set_ylabel("pelvis up axis")
        ang = np.linalg.norm(aa[:, 1:], axis=2)
        axs[2].imshow(ang.T, aspect="auto", cmap="magma", extent=[0, t[-1], 23, 0])
        axs[2].set_yticks(np.arange(23) + 0.5); axs[2].set_yticklabels(SMPL_JOINT_NAMES[1:], fontsize=5)
        axs[2].set_ylabel("joint rotation angle [rad]")
        q = R.axis_angle_to_quat(aa[:, 1:].reshape(-1, 3)).reshape(n, 23, 4)
        sp = R.angle_between(q[1:], q[:-1]) / dt
        axs[3].plot(t[1:], sp.max(axis=1)); axs[3].axhline(20, color="r", ls="--", lw=0.8)
        axs[3].set_ylabel("max joint speed [rad/s]")
    for ax in axs:
        _seams(ax, seam_frames)
    axs[3].set_xlabel("time [s] (50 Hz)")
    fig.suptitle(title or f"{mode}: {n} frames, {n / TELEOP_FPS:.2f} s")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png
