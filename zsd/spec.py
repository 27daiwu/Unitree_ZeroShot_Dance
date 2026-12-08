"""官方接口契约 (single source of truth).

Every constant here is transcribed from the Unitree document
《遥操作系统解决方案说明文档——可外发内容》, sections "运动控制DDS话题" / "各模式的 frame 格式"
and "动作管理功能".  Nothing in this module may be changed without re-checking the document:
the whole point of this project is that the wire format matches the robot exactly.

Confirmed by the document (不再猜测):
  * topic          rt/fsm/teleop/cmd
  * message type   std_msgs::msg::dds_::String_   (JSON object in .data)
  * rate           50 Hz, 20 ms;  frame_id starts at 0, +1 per frame, range [0, 2147483647]
  * frame          flat 1-D array of finite numbers, length fixed by the name suffix
  * robot          36 = root pos 3 + root quat 4 (qx,qy,qz,qw) + 29 joint angles
  * smpl_*         72 = 24 joints x 3 axis-angle (axis*angle, rad), SMPL Y-up, no sender-side
                   coordinate conversion, joint 0 pelvis = global, 1..23 = local to parent
"""

from __future__ import annotations

from typing import NamedTuple

# --------------------------------------------------------------------------- DDS transport
DDS_TOPIC = "rt/fsm/teleop/cmd"
DDS_MSG_TYPE = "std_msgs::msg::dds_::String_"

TELEOP_FPS = 50
FRAME_INTERVAL_S = 1.0 / TELEOP_FPS
FRAME_ID_MIN = 0
FRAME_ID_MAX = 2_147_483_647          # document: [0, 2147483647]

# --------------------------------------------------------------------------- mode table
# name suffix -> (frame length, human readable control mode)
SUFFIXES = {
    "_robot": (36, "根据机器人轨迹进行全身动作跟踪"),
    "_smpl_stable": (72, "SMPL 全身动作跟踪：高延时、稳定"),
    "_smpl_fast": (72, "SMPL 全身动作跟踪：低延时、快速"),
    "_arm_loco": (14, "控制双臂角度，可同时通过摇杆或运控速度指令行走"),
}

# The three modes this project implements.  _arm_loco is out of scope.
MODES = ("smpl_stable", "smpl_fast", "robot")
MODE_SUFFIX = {
    "smpl_stable": "_smpl_stable",
    "smpl_fast": "_smpl_fast",
    "robot": "_robot",
}
MODE_DIM = {m: SUFFIXES[s][0] for m, s in MODE_SUFFIX.items()}

# Both SMPL suffixes carry the *same* payload; only the robot-side tracking
# behaviour (latency vs stability) differs.  Documented explicitly because it
# decides that the two SMPL modes share one derived array.
SMPL_MODES = ("smpl_stable", "smpl_fast")
ROBOT_MODES = ("robot",)

# --------------------------------------------------------------------------- _robot layout
# Document table, frame indices (slices are [start, stop) ).
ROBOT_ROOT_POS = slice(0, 3)          # x, y, z   [m]
ROBOT_ROOT_QUAT = slice(3, 7)         # qx, qy, qz, qw  -> unit quaternion, no rotation = [0,0,0,1]
ROBOT_JOINT = slice(7, 36)            # 29 joint angles [rad]

ROBOT_JOINT_NAMES = (
    # left leg
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    # right leg
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    # waist  -- document order is yaw, roll, pitch (NOT the URDF rpy order)
    "waist_yaw", "waist_roll", "waist_pitch",
    # left arm
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    # right arm
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)
assert len(ROBOT_JOINT_NAMES) == 29

# Same joints with the URDF / Unitree SDK name suffix, used to cross-check any
# source that stores joint names (the PartyMimic npz does).
ROBOT_JOINT_NAMES_URDF = tuple(n + "_joint" for n in ROBOT_JOINT_NAMES)

# Document's default standing posture, used verbatim as the reference frame
# (根位置、根四元数、左腿、右腿、腰、左臂、右臂).
DEFAULT_ROBOT_FRAME = (
    0.0, 0.0, 0.77,
    0.0, 0.0, 0.0, 1.0,
    -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,
    -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,
    0.0, 0.0, 0.0,
    0.26, 0.14, -0.09, 0.96, 0.0, 0.0, 0.0,
    0.26, -0.14, 0.09, 0.96, 0.0, 0.0, 0.0,
)
assert len(DEFAULT_ROBOT_FRAME) == 36

# Document-documented index examples, kept as executable assertions so a careless
# edit of ROBOT_JOINT_NAMES cannot silently reorder the stream.
assert ROBOT_JOINT_NAMES[18] == "left_elbow"                      # frame[25] 是左肘
assert ROBOT_JOINT_NAMES[19:22] == ("left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw")   # frame[26:29]
assert ROBOT_JOINT_NAMES[26:29] == ("right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw")  # frame[33:36]

# --------------------------------------------------------------------------- _smpl_* layout
SMPL_ROOT = slice(0, 3)               # joint 0 pelvis, global axis-angle
SMPL_JOINT = slice(3, 72)             # joints 1..23, local to parent

# Document table: joint index -> frame index 3*j .. 3*j+3.
SMPL_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand",
)
assert len(SMPL_JOINT_NAMES) == 24

# Parents as stated by the document ("left_hand 父关节为 left_wrist" etc.) and as
# present in the standard SMPL 24-joint tree.  -1 = root.
SMPL_PARENTS = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
)
assert len(SMPL_PARENTS) == 24

# Document: "标准 SMPL 的 Y-up 坐标，不在发送端额外转换坐标系"
SMPL_UP_AXIS = "y"
SMPL_HAND_JOINTS = ("left_hand", "right_hand")   # not carried by an SMPL-X body track

# --------------------------------------------------------------------------- _arm_loco (reference only)
ARM_LOCO_DIM = 14
ARM_LOCO_JOINT_NAMES = (
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)
assert len(ARM_LOCO_JOINT_NAMES) == ARM_LOCO_DIM
assert ARM_LOCO_JOINT_NAMES == ROBOT_JOINT_NAMES[15:]   # arms only, same order


# --------------------------------------------------------------------------- official HTTP API
DEFAULT_BASE_URL = "http://192.168.123.161:8080"   # document: PC1 为用户提供端口

HTTP_ENDPOINTS = {
    "upload": ("PUT", "/upload/"),                  # curl -T motion.npz ".../upload/"
    "start_record": ("POST", "/start_record"),
    "stop_record": ("POST", "/stop_record"),
    "replay": ("POST", "/replay"),                  # ?episode_path=<path>
    "stop_replay": ("POST", "/stop_replay"),
    "list": ("GET", "/list"),
    "delete": ("POST", "/delete"),                  # ?name=<name>
}

# Document error codes (code != "OK" is a failure even when HTTP is 200).
ERROR_CODES = (
    "ERR_BAD_REQUEST", "ERR_UNSUPPORTED_ACTION", "ERR_UNSUPPORTED_MODE",
    "ERR_FSM_READ_FAILED", "ERR_FSM_NOT_READY", "ERR_FSM_OCCUPIED",
    "ERR_FSM_SET_FAILED", "ERR_FSM_TIMEOUT", "ERR_RECORDING_ACTIVE",
    "ERR_NO_ACTIVE_EPISODE", "ERR_RECORD_FAILED", "ERR_NO_EPISODE",
    "ERR_REPLAY_ACTIVE", "ERR_REPLAY_START_FAILED", "ERR_REPLAY_STOP_TIMEOUT",
    "ERR_EPISODE_EMPTY", "ERR_EPISODE_NO_ACTION", "ERR_DISK_FULL",
    "ERR_REMOTE_FETCH_FAILED", "ERR_PIPELINE_UNAVAILABLE", "ERR_TASK_CONFLICT",
    "ERR_INTERNAL",
)
# Document: teleop mode that must be active before sending DDS action frames.
TELEOP_FSM_ID = 505
# Document: replay paths must be built by the user as
#   file     : /unitree/data/robot_data_collector/<name>.npz
#   recording: /unitree/data/robot_data_collector/<name>/data/episode_000000
REPLAY_PATH_FILE_FMT = "/unitree/data/robot_data_collector/{filename}"
REPLAY_PATH_RECORD_FMT = "/unitree/data/robot_data_collector/{name}/data/episode_000000"


# --------------------------------------------------------------------------- helpers
class ModeSpec(NamedTuple):
    mode: str
    suffix: str
    dim: int
    description: str


def mode_spec(mode: str) -> ModeSpec:
    if mode not in MODE_SUFFIX:
        raise KeyError(f"unknown mode {mode!r}; implemented modes: {list(MODES)}")
    suffix = MODE_SUFFIX[mode]
    dim, desc = SUFFIXES[suffix]
    return ModeSpec(mode, suffix, dim, desc)


def stream_name(prefix: str, mode: str | None = None, *, suffix: str | None = None) -> str:
    """Build 'action stream name' = custom prefix + required suffix.

    The document is explicit that the suffix must be complete:
    ``demo_smpl_fast`` must not be written ``demo_smpl``.
    """
    if (mode is None) == (suffix is None):
        raise ValueError("give exactly one of mode= / suffix=")
    if suffix is None:
        suffix = mode_spec(mode).suffix
    if suffix not in SUFFIXES:
        raise ValueError(
            f"{suffix!r} is not a documented mode suffix; use one of {sorted(SUFFIXES)} "
            f"(document: demo_smpl_fast 不能写成 demo_smpl)"
        )
    prefix = (prefix or "").strip()
    if not prefix:
        raise ValueError("the name prefix must not be empty")
    if prefix.endswith("_"):
        raise ValueError(f"prefix {prefix!r} must not end with '_'")
    # The name must end with exactly one complete suffix: a prefix that already
    # carries one would double it up ("demo_robot" + "_robot").
    for known in SUFFIXES:
        if prefix.endswith(known):
            raise ValueError(
                f"prefix {prefix!r} already ends with the mode suffix {known!r}; "
                f"'{prefix}{suffix}' would carry two suffixes"
            )
    return f"{prefix}{suffix}"


def suffix_of(name: str) -> str | None:
    """Longest matching documented suffix, or None."""
    hits = [s for s in SUFFIXES if name.endswith(s)]
    return max(hits, key=len) if hits else None


def is_finite_frame(frame, dim: int) -> bool:
    """Document: 一维数组, 长度由 name 后缀决定, 所有值必须是有限数值 (no NaN / Infinity)."""
    import math

    if len(frame) != dim:
        return False
    for v in frame:
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return False
        if not math.isfinite(v):
            return False
    return True


__all__ = [n for n in dir() if not n.startswith("_")]
