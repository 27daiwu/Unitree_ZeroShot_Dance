"""Unified CLI.  Everything is offline / dry-run unless you add the explicit live flags.

  build      source -> three validated 50 Hz streams (data/derived)
  validate   re-check built streams (exit 1 on FAIL)
  viz        overview PNGs (artifacts/viz)
  info       what is built, hashes, document facts
  play       stream at 50 Hz over DDS.  DRY RUN unless --send --yes
  stop       ask a running `play` to stop (stop file); --replay also calls /stop_replay (needs --live)
  http       official motion-management API: upload|list|replay|stop-replay|delete|start-record|stop-record
             DRY RUN unless --live
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import http_api, pipeline as P, player, validate as V
from .spec import MODES, stream_name


def _cfg(a):
    return P.load_config(a.config)


def cmd_build(a):
    res, man = P.build_all(_cfg(a), modes=a.modes or MODES)
    bad = 0
    for m, (f, rep) in res.items():
        print(rep.text(), "\n")
        bad += 0 if rep.ok else 1
    print(f"wrote {len(res) - bad}/{len(res)} stream(s) to {_cfg(a)['derived_dir']}")
    return 1 if bad else 0


def cmd_validate(a):
    cfg = _cfg(a); bad = 0
    for m in a.modes or MODES:
        rep = V.validate_frames(P.load_derived(cfg, m), m, max_joint_speed=cfg["validate"]["max_joint_speed"],
                                max_root_speed=cfg["validate"]["max_root_speed"])
        print(rep.text(), "\n"); bad += 0 if rep.ok else 1
    return 1 if bad else 0


def cmd_viz(a):
    from . import viz
    cfg = _cfg(a); t = cfg["transitions"]; h = round(t["hold_s"] * 50)
    os.makedirs(P._abs("artifacts/viz"), exist_ok=True)
    for m in a.modes or MODES:
        if m == "smpl_stable" and "smpl_fast" in (a.modes or MODES):
            continue                                   # byte-identical payload to smpl_fast
        f = P.load_derived(cfg, m)
        if m == "robot":
            seams = (h + round(t["robot_lead_s"] * 50), len(f) - h - round(t["robot_tail_s"] * 50))
        elif t["smpl_rest"] == "zero":
            seams = (h + round(t["smpl_lead_s"] * 50), len(f) - h - round(t["smpl_tail_s"] * 50))
        else:
            seams = (h, len(f) - h)
        print(viz.plot_stream(f, m, P._abs(f"artifacts/viz/{cfg['dance']}_{m}.png"), seam_frames=seams))
    return 0


def cmd_info(a):
    cfg = _cfg(a)
    p = os.path.join(P._abs(cfg["derived_dir"]), f"{cfg['dance']}_manifest.json")
    if not os.path.exists(p):
        print("nothing built yet: ./zsd.sh build"); return 1
    man = json.load(open(p, encoding="utf-8"))
    for m, i in man["modes"].items():
        print(f"{m:12s} {i['frames']:5d} frames {i['duration_s']:6.2f} s  warn={i['warnings']}  sha256={i.get('sha256', '-')[:12]}")
    return 0


def cmd_play(a):
    cfg = _cfg(a); net = cfg["network"]
    prefix = a.prefix or net["name_prefix"]
    if a.send and not a.yes:
        print("error: --send also needs --yes (explicit confirmation); nothing was sent", file=sys.stderr)
        return 2
    if a.send:
        import time
        prefix = f"{prefix}_{time.time_ns()}"            # document: unique name per run
    frames = P.load_derived(cfg, a.mode)
    rep = V.validate_frames(frames, a.mode)
    if not rep.ok:
        print(rep.text()); print("refusing to play: validation FAILED"); return 1
    if a.send:
        print(f"about to stream {stream_name(prefix, a.mode)!r} on interface {a.interface or net['interface']} "
              f"domain {net['dds_domain']}; robot must already be in mode 505 and standing still.")
    player.play(frames, a.mode, prefix, interface=a.interface or net["interface"], domain=net["dds_domain"],
                send=a.send, yes=a.yes, loops=a.loops, hold_last=a.hold_last)
    return 0


def cmd_run(a):
    """One-shot: DDS init -> 505 -> stream -> back to walk/run.  Only runs when a human starts it."""
    from . import runner
    try:
        import unitree_sdk2py  # noqa: F401
    except ImportError:
        print("error: unitree_sdk2py not importable; run through ./zsd.sh (conda env unitree_sdk2)", file=sys.stderr)
        return 2
    cfg = _cfg(a); net = cfg["network"]
    frames = P.load_derived(cfg, a.mode)
    rep = V.validate_frames(frames, a.mode)
    if not rep.ok:
        print(rep.text()); print("refusing to run: validation FAILED"); return 1
    try:
        st = runner.run(frames, a.mode, a.prefix or net["name_prefix"], interface=a.interface or net["interface"],
                        domain=net["dds_domain"])
    except runner.RunnerError as e:
        print(f"error: {e}", file=sys.stderr); return 2
    return 0 if st.get("returned_to_walkrun") else 3


def cmd_anim(a):
    """Render skeleton GIF(s) for the requested modes (needs matplotlib; use ZSD_PYTHON=/usr/bin/python3)."""
    from . import anim as AN
    cfg = _cfg(a); t = cfg["transitions"]; h = round(t["hold_s"] * 50)
    os.makedirs(P._abs("artifacts/viz"), exist_ok=True)
    for m in a.modes or MODES:
        if m == "smpl_stable" and "smpl_fast" in (a.modes or MODES):
            continue
        f = P.load_derived(cfg, m)
        seams = (h + round(t["robot_lead_s"] * 50), len(f) - h - round(t["robot_tail_s"] * 50)) if m == "robot" else \
                (h + round(t["smpl_lead_s"] * 50), len(f) - h - round(t["smpl_tail_s"] * 50))
        out = AN.render_gif(f, m, P._abs(f"artifacts/viz/{cfg['dance']}_{m}_skeleton.gif"),
                            step=a.step, seams=seams)
        print(out)
    return 0


def cmd_stop(a):
    print("stop file written:", player.request_stop())
    print("note: stopping the stream restores the default motion; it does NOT leave 505 and is NOT an emergency stop.")
    if a.replay:
        print(json.dumps(http_api.Client(_cfg(a)["network"]["base_url"], live=a.live).stop_replay(), ensure_ascii=False))
    return 0


def cmd_http(a):
    c = http_api.Client(a.base_url or _cfg(a)["network"]["base_url"], live=a.live)
    if a.live:
        print("LIVE request to", c.base_url, file=sys.stderr)
    act = a.action
    if act == "upload":
        print("WARNING (待确认): the .npz internal format is not defined by the document; uploading the file as given.",
              file=sys.stderr)
        r = c.upload(a.arg)
    elif act == "list":
        r = c.list_files()
    elif act == "replay":
        r = c.replay(a.arg)
    elif act == "stop-replay":
        r = c.stop_replay()
    elif act == "delete":
        r = c.delete(a.arg)
    elif act == "start-record":
        r = c.start_record()
    else:
        r = c.stop_record()
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="zsd", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("validate", cmd_validate), ("viz", cmd_viz), ("anim", cmd_anim)):
        s = sub.add_parser(name); s.add_argument("modes", nargs="*", metavar="MODE",
                                                 help=f"any of {list(MODES)}; default all"); s.set_defaults(fn=fn)
        if name == "anim":
            s.add_argument("--step", type=int, default=5, help="render every Nth frame (default 5 = 10 fps)")
    sub.add_parser("info").set_defaults(fn=cmd_info)
    s = sub.add_parser("play"); s.set_defaults(fn=cmd_play)
    s.add_argument("mode", choices=list(MODES)); s.add_argument("--prefix"); s.add_argument("--interface")
    s.add_argument("--loops", type=int, default=1); s.add_argument("--hold-last", type=int, default=0)
    s.add_argument("--send", action="store_true", help="really publish to DDS")
    s.add_argument("--yes", action="store_true", help="confirm --send")
    s = sub.add_parser("run", help="one-shot: DDS init, enter 505, play, return to walk/run"); s.set_defaults(fn=cmd_run)
    s.add_argument("mode", choices=list(MODES)); s.add_argument("--prefix"); s.add_argument("--interface")
    s = sub.add_parser("stop"); s.set_defaults(fn=cmd_stop)
    s.add_argument("--replay", action="store_true"); s.add_argument("--live", action="store_true")
    s = sub.add_parser("http"); s.set_defaults(fn=cmd_http)
    s.add_argument("action", choices=["upload", "list", "replay", "stop-replay", "delete", "start-record", "stop-record"])
    s.add_argument("arg", nargs="?"); s.add_argument("--base-url"); s.add_argument("--live", action="store_true")
    a = ap.parse_args(argv)
    bad = [m for m in (getattr(a, "modes", None) or []) if m not in MODES]
    if bad:
        ap.error(f"unknown mode(s) {bad}; choose from {list(MODES)}")
    try:
        return a.fn(a)
    except (PermissionError, ValueError, FileNotFoundError, http_api.ApiError) as e:
        print(f"error: {e}", file=sys.stderr); return 2


if __name__ == "__main__":
    sys.exit(main())
