"""config -> three validated 50 Hz streams on disk.  Pure offline: no network, no robot."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

try:
    import yaml
except ImportError:          # the SDK conda env has no PyYAML: fall back to a parser for our simple config
    yaml = None

from . import convert as C
from . import repair as RP
from . import seam as S
from . import transition as TR
from . import validate as V
from .spec import MODES, TELEOP_FPS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scalar(v):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v.strip("'\"")


def mini_yaml(text):
    """Nested 'key: value' mappings, 2-space indent, # comments (all this project's config uses)."""
    root = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#")[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        key, _, val = line.strip().partition(":")
        val = val.strip()
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if val == "":
            parent[key] = {}
            stack.append((indent, parent[key]))
        else:
            parent[key] = _scalar(val)
    return root


def load_config(path=None):
    path = path or os.path.join(ROOT, "config", "default.yaml")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    cfg = yaml.safe_load(text) if yaml else mini_yaml(text)
    cfg["_path"] = os.path.abspath(path)
    return cfg


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def build_mode(cfg, mode, src=None):
    """Return (frames (N,dim) float64 @50 Hz, info dict)."""
    if mode not in MODES:
        raise KeyError(f"unknown mode {mode!r}; one of {list(MODES)}")
    src = src if src is not None else C.load_sources(_abs(cfg["source"]))
    t = cfg["transitions"]
    rep = []
    if mode == "robot":
        core = C.robot36_from_partymimic(src)
        if cfg["robot"]["rebase"]:
            core = S.rebase_robot36(core)
        if cfg["repair"]["enabled"]:
            core, rep = RP.repair_robot_jumps(core, max_speed=cfg["repair"]["max_speed"])
        out = TR.robot36_with_stand(core, hold_s=t["hold_s"], lead_s=t["robot_lead_s"],
                                    tail_s=t["robot_tail_s"], ease_s=t["ease_s"])
        origin = "PartyMimic 50 Hz GMR result (pm_* arrays), joint order checked by name"
    else:
        core = C.build_smpl72(src["smpl_root_orient"], src["smpl_pose_body"], float(src["smpl_fps"]),
                              zero_initial_yaw=cfg["smpl"]["zero_initial_yaw"])
        if cfg["repair"]["enabled"]:
            core, nfix = TR.despike_smpl72(core)
            rep = [{"smpl_spikes_fixed": int(nfix)}]
        if t["smpl_rest"] == "stand":
            out = TR.smpl72_with_stand(core, hold_s=t["hold_s"], lead_s=t["smpl_lead_s"],
                                       tail_s=t["smpl_tail_s"], ease_s=t["ease_s"])
        else:
            out = S.add_transitions_smpl72(core, hold_s=t["hold_s"], lead_s=t["smpl_lead_s"],
                                           tail_s=t["smpl_tail_s"], rest=t["smpl_rest"])
        origin = "SMPL-X body track 30 Hz -> slerp 50 Hz, pelvis Z-up->Y-up, hands zero"
    info = {"mode": mode, "origin": origin, "fps": TELEOP_FPS, "core_frames": int(len(core)),
            "frames": int(len(out)), "duration_s": round(len(out) / TELEOP_FPS, 3), "repairs": rep}
    return out, info


def build_all(cfg, modes=MODES, save=True):
    src = C.load_sources(_abs(cfg["source"]))
    out_dir = _abs(cfg["derived_dir"])
    os.makedirs(out_dir, exist_ok=True)
    manifest = {"dance": cfg["dance"], "source": cfg["source"], "source_sha256": sha256_file(_abs(cfg["source"])),
                "config": {k: cfg[k] for k in ("transitions", "robot", "smpl", "repair")}, "modes": {}}
    results = {}
    for m in modes:
        frames, info = build_mode(cfg, m, src)
        rep = V.validate_frames(frames, m, max_joint_speed=cfg["validate"]["max_joint_speed"],
                                max_root_speed=cfg["validate"]["max_root_speed"])
        info["validation_ok"] = rep.ok
        info["warnings"] = [c.name for c in rep.checks if c.status == V.WARN]
        if save and rep.ok:
            p = os.path.join(out_dir, f"{cfg['dance']}_{m}.npy")
            np.save(p, frames)
            info["file"] = os.path.relpath(p, ROOT)
            info["sha256"] = sha256_file(p)
        manifest["modes"][m] = info
        results[m] = (frames, rep)
    if save:
        with open(os.path.join(out_dir, f"{cfg['dance']}_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    return results, manifest


def load_derived(cfg, mode):
    p = os.path.join(_abs(cfg["derived_dir"]), f"{cfg['dance']}_{mode}.npy")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not built yet -- run: ./zsd.sh build")
    return np.load(p)
