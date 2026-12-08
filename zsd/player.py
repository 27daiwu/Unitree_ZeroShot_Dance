"""50 Hz publisher for rt/fsm/teleop/cmd (std_msgs::msg::dds_::String_).

Safety: nothing connects on import.  play() is a DRY RUN unless the caller passes
send=True AND yes=True.  Only a human running the CLI on the robot PC with those flags
can reach the robot; the development tooling never does.

Stopping: Ctrl+C, or request_stop() (creates a stop file the running sender polls every
tick).  Per the document, stopping the stream restores the default motion; it keeps the
robot in mode 505 and is NOT an emergency stop.

unitree_sdk2py is imported lazily, so build / validate / viz / tests need no SDK.
"""

from __future__ import annotations

import json
import os
import time

from .spec import DDS_TOPIC, FRAME_ID_MAX, FRAME_INTERVAL_S, MODE_DIM, is_finite_frame, stream_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOP_FILE = os.path.join(ROOT, "artifacts", "zsd.stop")


def make_payloads(frames, mode, prefix, *, start_id=0, loops=1, hold_last=0):
    """Yield (frame_id, json_str): one JSON per 20 ms tick, frame_id +1 per tick from start_id."""
    dim = MODE_DIM[mode]
    name = stream_name(prefix, mode)
    fid = int(start_id)
    seq = list(frames) + [frames[-1]] * int(hold_last)
    for _ in range(max(1, int(loops))):
        for row in seq:
            if not is_finite_frame(row, dim):
                raise ValueError(f"frame {fid} is not a finite {dim}-vector; refusing to send")
            if fid > FRAME_ID_MAX:
                raise ValueError("frame_id would exceed 2147483647")
            yield fid, json.dumps({"name": name, "frame_id": fid, "frame": [float(v) for v in row]},
                                  allow_nan=False)
            fid += 1


def request_stop(stop_file=STOP_FILE):
    """Ask a running sender to stop (used by `zsd.sh stop`)."""
    os.makedirs(os.path.dirname(stop_file), exist_ok=True)
    with open(stop_file, "w") as f:
        f.write(str(time.time()))
    return stop_file


def _real_publisher(interface, domain):  # pragma: no cover - needs SDK + robot network
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    ChannelFactoryInitialize(int(domain), interface)
    pub = ChannelPublisher(DDS_TOPIC, String_)
    pub.Init()
    msg = String_(data="")

    def write(s):
        msg.data = s
        pub.Write(msg)
    return write


def play(frames, mode, prefix, *, interface="eth0", domain=0, send=False, yes=False, loops=1,
         hold_last=0, publisher=None, realtime=None, stop_file=STOP_FILE,
         clock=time.perf_counter, sleep=time.sleep, log=print):
    """Stream frames at 50 Hz.  Returns a stats dict.

    send=False (default): nothing is published; payloads are still built and checked.
    send=True needs yes=True, otherwise PermissionError.  A `publisher(str)` may be injected (tests).
    """
    if send and not yes:
        raise PermissionError("real send needs both send=True and yes=True (CLI: --send --yes)")
    if send and publisher is None:
        publisher = _real_publisher(interface, domain)
    realtime = send if realtime is None else realtime
    if os.path.exists(stop_file):
        os.remove(stop_file)                      # stale request from an earlier run

    name = stream_name(prefix, mode)
    log(f"[{'SEND' if send else 'DRY-RUN'}] stream {name!r}  topic {DDS_TOPIC}  realtime={realtime}")
    sent, late, max_lag, stopped = 0, 0, 0.0, "finished"
    nxt = clock()
    try:
        for fid, payload in make_payloads(frames, mode, prefix, loops=loops, hold_last=hold_last):
            if os.path.exists(stop_file):
                stopped = "stop file"
                break
            if publisher is not None:
                publisher(payload)
            sent += 1
            nxt += FRAME_INTERVAL_S
            if realtime:
                rest = nxt - clock()
                if rest > 0:
                    sleep(rest)
                else:
                    late += 1
                    max_lag = max(max_lag, -rest)
                    nxt = clock()                 # as the document's example: resync after an overrun
    except KeyboardInterrupt:
        stopped = "Ctrl+C"
    log(f"stopped ({stopped}): {sent} frame(s), {late} late tick(s), max lag {max_lag * 1000:.1f} ms")
    return {"name": name, "sent": sent, "late_ticks": late, "max_lag_s": max_lag, "stopped_by": stopped,
            "dry_run": not send}
