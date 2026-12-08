<<<<<<< HEAD
# Unitree_ZeroShot_Dance

免训练舞蹈播放工具：把已提取的 `shuo_ai_ni` 动作转成宇树遥操作 505 接口要求的 50 Hz 帧流。  
依据《遥操作系统解决方案说明文档——可外发内容》。

> **安全**：开发与验证全部离线完成，**AI 从未连接机器人**。  
> `run` 由你手动执行；`play` / `http` 有实发标志时同样由你手动执行。  
> 不修改 PartyMimic，不运行任何强化学习训练。

---

## 三种模式

| 模式 | name 后缀 | frame | 数据来源 |
|---|---|---|---|
| `smpl_stable` | `_smpl_stable` | 72 | SMPL-X 体部轨迹 30 Hz → slerp 50 Hz，pelvis Z-up→Y-up |
| `smpl_fast` | `_smpl_fast` | 72 | 同上（载荷逐字节相同；仅机器人端跟踪行为不同）|
| `robot` | `_robot` | 36 | PartyMimic GMR 50 Hz 结果，按名字核对关节顺序 |

---

## 快速使用

### 准备（只需执行一次，全部离线）

```bash
# 1. 生成 50 Hz 数据
./zsd.sh build            # -> data/derived/*.npy + manifest.json

# 2. 离线校验（可选）
./zsd.sh validate

# 3. 预览曲线图
./zsd.sh viz

# 4. 骨架动画 GIF（需要 matplotlib，自动用系统 python）
ZSD_PYTHON=/usr/bin/python3 ./zsd.sh anim
# 输出: artifacts/viz/shuo_ai_ni_robot_skeleton.gif
#       artifacts/viz/shuo_ai_ni_smpl_fast_skeleton.gif
```

---

## 一键启动命令（你手动执行，机器人必须站立且网络已连通）

> 程序依次完成：DDS 初始化 → 切到 505 → 静置 1 s → 播放 → 正常结束后切回走跑模式。  
> Ctrl+C 或 `./zsd.sh stop` 可随时中止，中止后也会切回走跑模式。

```bash
# smpl_stable 模式（27.18 s，含站姿过渡）
./zsd.sh run smpl_stable

# smpl_fast 模式（27.18 s，含站姿过渡）
./zsd.sh run smpl_fast

# robot 模式（27.18 s，含站姿过渡 + 毛刺修复）
./zsd.sh run robot
```

**停止命令**（三种模式通用）：
```bash
./zsd.sh stop
```
> 停止发送后机器人恢复默认动作，仍留在 505 模式，不是急停。

**指定网卡**：
```bash
./zsd.sh run robot --interface eth0
```

---

## 其他命令

```bash
./zsd.sh info                            # 查看已构建数据的帧数、时长和 sha256
./zsd.sh play robot                      # dry-run，只构造 JSON，不发送
./zsd.sh http list --live                # 查看机器人上的动作文件
./zsd.sh http replay /unitree/data/robot_data_collector/x.npz --live
./zsd.sh http stop-replay --live
```

---

## Python 环境

| 命令 | 推荐 Python |
|---|---|
| `run` | `./zsd.sh`（默认用 conda `unitree_sdk2`，含 SDK + cyclonedds）|
| `build` / `validate` / `info` | 任意（系统 `/usr/bin/python3` 或 conda 均可）|
| `viz` / `anim` | `ZSD_PYTHON=/usr/bin/python3 ./zsd.sh`（系统 python 有 matplotlib）|

换 Python：`ZSD_PYTHON=/path/to/python ./zsd.sh ...`

---

## 数据与修复说明

### 修复内容（仅改异常窗口，时间轴不变）

| 位置 | 修复前峰值 | 修复后峰值 | 方法 |
|---|---|---|---|
| 50Hz 第 242–253 帧，右肩 pitch/roll/yaw | 20.7 rad/s | 8.1 rad/s | 五次样条桥接 |
| 50Hz 第 267–285 帧，左肩全部 + 腰 roll | 49.3 rad/s | 11.1 rad/s | 五次样条桥接 |

GMR `right_elbow` 周期性出现约 15–19 rad/s：是真实的舞蹈节拍，保留。  
SMPL 肘部事件为平滑的手臂伸展，无单帧野值需要修复。

### 首尾衔接

| 阶段 | 时长 |
|---|---|
| 站姿静止 | 1 s |
| 站姿 → 舞蹈起点（五次样条，含速度匹配）| 2 s |
| 舞蹈首 1 s：路径不变，速度从 0 缓入 | 1 s（包含在舞蹈段内）|
| 舞蹈主体 | 15.18 s |
| 舞蹈末 1 s：路径不变，速度缓出至 0 | 1 s（包含在舞蹈段内）|
| 末帧 → 站姿（五次样条）| 3 s |
| 站姿静止 | 1 s |

**robot 模式起点提示**：首帧本身在高速运动，经速度匹配和限位约束后过渡台阶已尽量缩小；  
请先在安全环境观察起点表现。

---

## 已核对的约定（文档明确）

- 话题 `rt/fsm/teleop/cmd`，`String_`，JSON `{name, frame_id, frame}`，50 Hz，`frame_id` 从 0 起 +1。
- `name` 必须包含完整后缀；`run` 命令自动加 `time_ns` 保证每次唯一。
- 29 关节顺序：左腿6、右腿6、腰(yaw,roll,pitch)、左臂7、右臂7；`tests/test_spec.py` 逐项断言。
- 四元数 **xyzw**（已用 FK 数值验证）。
- SMPL 轴角 `axis*angle`，范围 [0, π]，hand joints 置 0。
- SMPL-X 轨迹世界系为 Z-up（FK 验证），发送前对 pelvis 加固定旋转换至 Y-up。
- 30 → 50 Hz：向量线性，四元数/轴角 slerp，不外推（546 帧 → 909 帧）。

## 待确认（文档未明确，未自行假设）

1. **上传 NPZ 的内部格式**（键名、形状、fps）：`http upload` 只原样上传你提供的文件，不生成 NPZ。
2. **upload 返回路径与 replay 的 `episode_path` 对应关系**：用 `http list` 核实后再拼接。
3. **SMPL 起止行为**：pelvis 偏航是绝对还是相对朝向；`smpl.zero_initial_yaw: false` 可在配置里改。
4. **切回走跑的 SDK 调用**：`runner.py` 用 `SwitchToInternalCtrl(WALKRUN)`，失败时打印错误并提示用 `/stop_replay`。
5. **robot 根位置是否需要重置到原点**：当前默认重置，可在配置里改 `robot.rebase: false`。

---

## 目录结构

```
zsd/spec.py         文档契约（唯一事实来源）
zsd/rotations.py    四元数 / 轴角
zsd/resample.py     30→50 Hz slerp
zsd/convert.py      源数据 → 72 / 36 维
zsd/repair.py       局部毛刺修复（五次样条桥接）
zsd/transition.py   ease-in/out + 站姿过渡
zsd/seam.py         rebase + 旧版平滑过渡（pipeline 仍可回退）
zsd/validate.py     严格校验（FAIL / WARN）
zsd/g1.py           URDF 关节限位
zsd/skeleton.py     机器人 / SMPL 正向运动学
zsd/anim.py         离线骨架动画 GIF（双视角）
zsd/viz.py          离线曲线总览图
zsd/player.py       50 Hz DDS 发送（可注入，默认 dry-run）
zsd/runner.py       一键运行：DDS init → 505 → 播放 → 走跑
zsd/pipeline.py     配置 → 构建
zsd/cli.py          统一 CLI
config/default.yaml 唯一配置文件
scripts/extract_sources.py  只读导入源数据（只需执行一次）
tests/              99 项离线测试
artifacts/viz/      曲线图 + 骨架 GIF
data/derived/       构建产物 *.npy + manifest.json
data/source/        只读导入的源数据
data/robot/         URDF（本地副本，只读）
```

---

## 测试

```bash
/usr/bin/python3 -m unittest discover -s tests -t .
# Ran 99 tests in 2.0s   OK   (全部离线，无网络无机器人)
```
=======
# Unitree_ZeroShot_Dance
>>>>>>> 36195842ce0f75e6075502f1fb260b1341b64f28
