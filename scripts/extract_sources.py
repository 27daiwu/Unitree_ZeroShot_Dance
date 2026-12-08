#!/usr/bin/env python3
"""One-off, READ-ONLY import of the existing shuo_ai_ni extraction results.

Nothing under PartyMimic / the dataset dir is modified; files are only read and
their sha256 recorded.  Output: data/source/shuo_ai_ni_sources.npz + .json

Run with any python that can unpickle the dataset pkl (the PartyMimic venv, numpy 2.x):
    /home/unitree/workwpace/zjy_ws/PartyMimic/.venv/bin/python scripts/extract_sources.py
Afterwards the project itself only needs plain npz (numpy >= 1.21).
"""
import argparse
import hashlib
import json
import os
import pickle

import numpy as np

DATASET = "/home/unitree/motion_datasets/video/shuo_ai_ni"
PM_NPZ = ("/home/unitree/workwpace/zjy_ws/PartyMimic/results/_salvage/shuo_ai_ni/"
          "motions/shuo_ai_ni/shuo_ai_ni.npz")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--partymimic-npz", default=PM_NPZ)
    ap.add_argument("--out", default=os.path.join(HERE, "data", "source", "shuo_ai_ni_sources.npz"))
    a = ap.parse_args()

    files = {
        "smplx_track_1": os.path.join(a.dataset, "smplx_track_1.npz"),
        "smplx": os.path.join(a.dataset, "smplx.npz"),
        "robot_motion_pkl": os.path.join(a.dataset, "robot_motion.pkl"),
        "csv": os.path.join(a.dataset, "shuo_ai_ni.csv"),
        "partymimic_npz": a.partymimic_npz,
    }
    prov = {k: {"path": p, "size": os.path.getsize(p), "sha256": sha256(p)} for k, p in files.items()}
    prov["smplx_equals_track_1"] = prov["smplx"]["sha256"] == prov["smplx_track_1"]["sha256"]

    s = np.load(files["smplx_track_1"], allow_pickle=True)
    with open(files["robot_motion_pkl"], "rb") as f:
        g = pickle.load(f)
    pm = np.load(files["partymimic_npz"], allow_pickle=True)
    csv = np.loadtxt(files["csv"], delimiter=",")

    out = dict(
        # SMPL-X body track (video estimate), 30 Hz.  World frame = Z-up (verified by FK, see README).
        smpl_root_orient=s["root_orient"].astype(np.float64),
        smpl_pose_body=s["pose_body"].astype(np.float64),
        smpl_trans=s["trans"].astype(np.float64),
        smpl_betas=s["betas"].astype(np.float64),
        smpl_fps=np.float64(s["mocap_frame_rate"]),
        smpl_gender=str(s["gender"]),
        # GMR raw retarget, 30 Hz.  root_rot is xyzw.
        gmr_root_pos=np.asarray(g["root_pos"], np.float64),
        gmr_root_quat_xyzw=np.asarray(g["root_rot"], np.float64),
        gmr_dof_pos=np.asarray(g["dof_pos"], np.float64),
        gmr_fps=np.float64(g["fps"]),
        gmr_robot_type=str(g["robot_type"]),
        # PartyMimic already-extracted 50 Hz clip (npz: wxyz) and its csv (already 36-dim, xyzw).
        pm_fps=np.float64(np.asarray(pm["fps"]).reshape(-1)[0]),
        pm_joint_pos=pm["joint_pos"].astype(np.float64),
        pm_root_pos=pm["body_pos_w"][:, 0].astype(np.float64),
        pm_root_quat_wxyz=pm["body_quat_w"][:, 0].astype(np.float64),
        pm_joint_names=np.asarray(pm["joint_names"]).astype(str),
        pm_root_z_offset_m=np.float64(np.asarray(pm["root_z_offset_m"]).reshape(-1)[0]),
        pm_foot_z=np.stack([pm["body_pos_w"][:, 6, 2], pm["body_pos_w"][:, 12, 2]], axis=1).astype(np.float64),
        pm_csv36=csv,
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **out)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
    print("wrote", a.out)
    for k, v in out.items():
        print(f"  {k:20s} {getattr(v, 'shape', '')}")
    print("smplx.npz == smplx_track_1.npz :", prov["smplx_equals_track_1"])


if __name__ == "__main__":
    main()
