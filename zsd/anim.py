"""Offline skeleton animation (GIF) for robot (36) and SMPL (72) streams. matplotlib Agg + PIL. No network.

Both skeletons are drawn Z-up, camera following the pelvis.  SMPL (Y-up) is mapped (x,y,z)->(x,-z,y), det=+1.
The title shows time and a phase tag (hold / lead-in / dance / lead-out) when seams are given.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from . import skeleton as SK  # noqa: E402
from .spec import TELEOP_FPS  # noqa: E402


def _points(frames, mode):
    """-> (T,K,3) joint points Z-up, list of (i,j) bones, per-bone colour."""
    if mode == "robot":
        pos, edges = SK.robot_fk(frames)
        names = list(pos)
        idx = {n: i for i, n in enumerate(names)}
        pts = np.stack([pos[n] for n in names], axis=1)
        bones = [(idx[a], idx[b]) for a, b in edges]
        cols = ["tab:red" if ("left" in names[b]) else "tab:blue" if ("right" in names[b]) else "k" for _, b in bones]
    else:
        p, edges = SK.smpl_fk(frames)
        pts = np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)
        pts = pts - pts[:, :1] * np.array([0, 0, 0])      # keep absolute height
        bones = list(edges)
        left = {1, 4, 7, 10, 13, 16, 18, 20}
        right = {2, 5, 8, 11, 14, 17, 19, 21}
        cols = ["tab:red" if b in left else "tab:blue" if b in right else "k" for _, b in bones]
    return pts, bones, cols


def _phase(t, seams):
    if not seams:
        return ""
    a, b = seams
    return "dance" if a <= t < b else ("stand/lead-in" if t < a else "lead-out/stand")


def render_gif(frames, mode, out_path, *, step=4, size=420, seams=None, radius=1.1):
    f = np.asarray(frames, dtype=np.float64)
    pts, bones, cols = _points(f, mode)
    centre0 = pts[:, 0 if mode != "robot" else 0]
    imgs = []
    dpi = 100
    fig = plt.figure(figsize=(size * 2 / dpi, size / dpi), dpi=dpi)
    ax_a = fig.add_subplot(1, 2, 1, projection="3d")
    ax_b = fig.add_subplot(1, 2, 2, projection="3d")
    floor = pts[..., 2].min()
    for t in range(0, len(f), max(1, int(step))):
        c = centre0[t]
        for ax, (el, az) in ((ax_a, (12, -60)), (ax_b, (12, 30))):
            ax.cla()
            for (i, j), col in zip(bones, cols):
                ax.plot([pts[t, i, 0], pts[t, j, 0]], [pts[t, i, 1], pts[t, j, 1]], [pts[t, i, 2], pts[t, j, 2]],
                        color=col, lw=1.6)
            ax.scatter(*pts[t].T, s=4, color="k")
            ax.set_xlim(c[0] - radius, c[0] + radius)
            ax.set_ylim(c[1] - radius, c[1] + radius)
            ax.set_zlim(floor, floor + 2 * radius)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=el, azim=az)
            ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        fig.suptitle(f"{mode}  t={t / TELEOP_FPS:5.2f}s  frame {t}  {_phase(t, seams)}", fontsize=9)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig)
    dur = int(round(1000.0 * step / TELEOP_FPS))
    imgs[0].save(out_path, save_all=True, append_images=imgs[1:], duration=dur, loop=0, optimize=False)
    return out_path
