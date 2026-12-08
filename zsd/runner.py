"""One-shot runner: DDS init -> enter 505 -> stream at 50 Hz -> return to walk/run.

Only a human starting `./zsd.sh run <mode>` on the robot network reaches the robot; the
development tooling never calls run().  unitree_sdk2py is imported lazily.

Steps (all in run()):
  1. ChannelFactoryInitialize(domain, interface)
  2. LocoClient: GetFsmId; if not 505 -> SetFsmId(505); poll GetFsmId until 505 (timeout)
  3. wait settle_s, then player.play(...) at 50 Hz (name made unique per run)
  4. finally (normal end, Ctrl+C, error): stop sending, then return to walk/run
     via LocoClient.SwitchToInternalCtrl(WALKRUN).

待确认 (document does not say): which SDK call leaves 505 for walk/run.  The document only states
that /stop_replay returns to walk/run.  SwitchToInternalCtrl(WALKRUN) is the only walk/run switch in the
local SDK; if it fails the runner prints the error and the HTTP fallback `./zsd.sh stop`.
"""

from __future__ import annotations

import time

from . import player
from .spec import TELEOP_FSM_ID, stream_name


class RunnerError(RuntimeError):
    pass


class SdkFsm:  # pragma: no cover - needs SDK + robot network
    def __init__(self, interface, domain, timeout=10.0):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.g1.loco.g1_loco_api import InternalFsmMode
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        ChannelFactoryInitialize(int(domain), interface)
        self._mode = InternalFsmMode
        self.c = LocoClient()
        self.c.SetTimeout(float(timeout))
        self.c.Init()

    def get_fsm_id(self):
        code, val = self.c.GetFsmId()
        if code != 0:
            raise RunnerError(f"GetFsmId failed, code {code}")
        return val

    def set_fsm_id(self, fsm_id):
        code = self.c.SetFsmId(int(fsm_id))
        if code != 0:
            raise RunnerError(f"SetFsmId({fsm_id}) failed, code {code}")

    def to_walkrun(self):
        code = self.c.SwitchToInternalCtrl(self._mode.WALKRUN)
        if code != 0:
            raise RunnerError(f"SwitchToInternalCtrl(WALKRUN) failed, code {code}")


def enter_teleop(fsm, *, timeout_s=10.0, poll_s=0.2, clock=time.monotonic, sleep=time.sleep):
    if fsm.get_fsm_id() != TELEOP_FSM_ID:
        fsm.set_fsm_id(TELEOP_FSM_ID)
    t0 = clock()
    while True:
        if fsm.get_fsm_id() == TELEOP_FSM_ID:
            return
        if clock() - t0 > timeout_s:
            raise RunnerError(f"fsm id did not reach {TELEOP_FSM_ID} within {timeout_s}s")
        sleep(poll_s)


def run(frames, mode, prefix, *, interface, domain, fsm=None, settle_s=1.0, enter_timeout_s=10.0,
        publisher=None, sleep=time.sleep, clock=time.perf_counter, log=print, **play_kw):
    """Returns the play() stats dict plus 'returned_to_walkrun'."""
    fsm = fsm or SdkFsm(interface, domain)
    name_prefix = f"{prefix}_{time.time_ns()}"          # document: unique name per run
    log(f"[1/4] DDS ready on {interface} domain {domain}; stream {stream_name(name_prefix, mode)!r}")
    enter_teleop(fsm, timeout_s=enter_timeout_s, sleep=sleep)
    log(f"[2/4] fsm id = {TELEOP_FSM_ID} (teleop)")
    stats, back, err = None, False, None
    try:
        sleep(settle_s)
        log("[3/4] streaming (Ctrl+C or `./zsd.sh stop` to stop)")
        stats = player.play(frames, mode, name_prefix, interface=interface, domain=domain, send=True, yes=True,
                            publisher=publisher, sleep=sleep, clock=clock, log=log, **play_kw)
    finally:
        try:
            fsm.to_walkrun()
            back = True
            log("[4/4] returned to walk/run")
        except Exception as e:                           # report, never hide
            err = e
            log(f"[4/4] FAILED to return to walk/run: {e}\n      fallback: ./zsd.sh stop")
    out = dict(stats or {})
    out["returned_to_walkrun"] = back
    if err and stats is not None:
        out["walkrun_error"] = str(err)
    return out
