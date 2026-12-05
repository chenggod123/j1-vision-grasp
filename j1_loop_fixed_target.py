# -*- coding: utf-8 -*-
"""
J1 视觉抓取循环 V2.0（顺时针放置 + 初始姿态复位 + 目标重新确认）
保留原相机、标定、红块检测、IK求解函数和串口执行器；
新增J1 Studio仿真门禁，由Studio生成完整计划，PASS后控制器执行同一份计划。

V1 行为：
1. 复用原标准相机程序的实时棋盘标定与红块检测；目标稳定性沿用旧检测器内置的连续3帧判断；
2. 复用原高位对准程序：若机械臂处于原厂中位，可自动先到目标上方 Z90；
3. 复用原抓放运动学和 PWM 插补原则；
4. 抓取下降至 Z40，放置下降至 Z55，闭爪后保持005；
5. 抬升后底座顺时针旋转90°，放置后先返回抓取点高位，再倒序执行本轮高位进入轨迹，回到本轮启动时的六路PRAD初始姿态；
6. 回到初始姿态后，目标从抓取区消失12帧再重新布防；下一轮重新识别、计算XY和底座平面距离，再规划抓取。
7. 串口连接/PRAD回读后重新采集稳定目标；运动规划后再次校验锁定点，偏差≤3mm。
8. 高位对准后允许机械臂遮挡目标，使用运动前锁定的坐标完成下降抓取；若目标仍可见且偏移超过3mm，则等待一次人工目视确认，超时停止。
7. 新增简洁仪表盘；棋盘角点/凸包等诊断图层默认隐藏，按D显示。

重要限制：
- 每轮复位后重新识别红块XY，并从初始姿态重新规划高位进入轨迹；
  不再要求新目标与上一轮位置相差不超过3mm。
- 机械臂必须处于原厂中位，或当前红块正上方的已验证高位姿态。
- PRAD只能验证舵机回读，不等于夹取/放置的物理视觉验收。
- 按 Q/Esc 请求停止后续发送；异常时仍应准备切断舵机动力电源。
- 默认只预览；纯仿真使用 --simulate-only，不连接串口；真实运动必须显式加 --execute 并输入 YES。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
STUDIO_DIR = ROOT / "j1_studio"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))
from simulation_gate import wait_for_simulation_plan

CAMERA_FILE = ROOT / "j1_camera_v20.py"
PICK_FILE = ROOT / "j1_pick_v20.py"
LOG_ROOT = ROOT / "J1_循环运行记录"
WINDOW_NAME = "J1 VISION | AUTO PICK & PLACE | HOME RESET"

# 每轮按实时XY重新规划高位进入路径，不限制跨轮坐标变化。
TARGET_CLEAR_FRAMES = 12
CAMERA_MOTION_TIMEOUT_S = 2.0
CAMERA_START_TIMEOUT_S = 30.0
READBACK_START_TOL_US = 15
READBACK_TOL_US = 75
TARGET_REACQUIRE_TIMEOUT_S = 12.0
TARGET_REACQUIRE_TOL_MM = 3.0

# 已验证的固定工作参数
PICK_Z_MM = 40.0
PLACE_Z_MM = 55.0
APPROACH_Z_MM = 90.0
ROTATION_DEG = 90.0  # rotate_clockwise_vision_xy 的正角度 = 顺时针90°


def load_module(name: str, path: Path):
    """按文件路径导入模块；先登记sys.modules，避免dataclass导入异常。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少依赖文件：{path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模块：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_existing():
    """加载旧抓放模块，并由它按原方式加载旧相机/IK/串口模块。"""
    pick = load_module("j1_cycle_existing_pick", PICK_FILE)
    base = pick.read_existing()
    required = (
        "Session", "LiveBoardCalibration", "CameraStream", "Measurement",
        "measure_frame", "fresh_measurement",
        "solve_pose", "build_high_approach", "load_factory_data",
        "ESP32Link", "find_ch340_port", "rotate_clockwise_vision_xy",
    )
    missing = [name for name in required if not hasattr(base, name)]
    if missing:
        raise RuntimeError(f"旧相机程序缺少接口：{missing}")
    return pick, base


def append_point(base, pick, segment, current, target, stage, *, per_step=None, duration=None):
    kwargs = {}
    if per_step is not None:
        kwargs["per_step"] = per_step
    if duration is not None:
        kwargs["duration"] = duration
    return pick.append_interpolation(base, segment, current, target, stage, **kwargs)


def build_cycle_plan(base, pick, x: float, y: float, current: dict[int, int], high_end_pose: dict[int, int] | None = None):
    """
    直接调用用户上传的旧单次抓放程序 build_plan。
    不重写下降高度、夹爪、抬升、顺时针旋转、放置和 RETURN_HIGH 复位轨迹。
    本函数只补充循环日志需要的距离、动作总数和轨迹审计字段。
    """
    x, y = float(x), float(y)
    if pick.PLACE_Z != PLACE_Z_MM:
        raise RuntimeError("放置高度配置不一致")
    plan = pick.build_plan(base, x, y, current)
    segments = plan["segments"]

    # RETURN_HIGH末尾对齐HIGH_APPROACH规划终点。
    if high_end_pose is not None:
        if set(high_end_pose) != set(range(6)):
            raise RuntimeError("高位终点缺少舵机数据")
        if not segments.get("RETURN_HIGH"):
            raise RuntimeError("缺少RETURN_HIGH轨迹")

        target_pose = {i: int(high_end_pose[i]) for i in range(6)}
        current_end = {i: int(plan["end_high_pose_us"][i]) for i in range(6)}
        delta = {i: target_pose[i] - current_end[i] for i in range(6)}
        max_delta = max(abs(v) for v in delta.values())

        if delta[5] != 0:
            raise RuntimeError("夹爪状态不一致，拒绝自动修正")
        if max_delta > 20:
            raise RuntimeError(f"高位对齐差值{max_delta}us超过20us，拒绝运动")

        if max_delta:
            correction = []
            aligned = append_point(
                base, pick, correction, current_end, target_pose,
                "RETURN_HIGH_ALIGN", per_step=10, duration=pick.MOVE_MS
            )
            segments["RETURN_HIGH"].extend(correction)
            plan["end_high_pose_us"] = dict(aligned)

        plan["return_high_alignment_delta_us"] = delta
        plan["return_high_alignment_max_delta_us"] = max_delta
    all_commands = [item for values in segments.values() for item in values]

    plan["xy_pick_distance_from_base_mm"] = round(math.hypot(x, y), 3)
    plan["rotation"] = "CLOCKWISE_90_DEG"
    plan["rotation_pwm_direction"] = "DECREASING"
    rotation_segment = segments.get("ROTATE_CW90", [])
    if rotation_segment:
        plan["rotation_pwm_target_us"] = int(rotation_segment[-1]["pose"][0])
    plan["target_source"] = "LIVE_CAMERA_RED_BLOCK_XY"
    plan["pick_z_mm"] = PICK_Z_MM
    plan["place_z_mm"] = PLACE_Z_MM
    plan["move_duration_ms"] = int(getattr(pick, "MOVE_MS", 120))
    plan["rotation_step_limit_us"] = int(getattr(pick, "ANGLE_STEP_PWM", 40))
    plan["total_batches"] = sum(len(values) for values in segments.values())
    plan["max_adjacent_pwm_delta_us"] = max(
        (
            max(abs(a["pose"][i] - b["pose"][i]) for i in range(6))
            for a, b in zip(all_commands, all_commands[1:])
        ),
        default=0,
    )
    plan["min_estimated_finger_tip_z_mm"] = min(
        item["tip_z_estimate_mm"] for item in all_commands
    )
    return plan

def drop_is_outside_board_hull(base, model, drop_xy):
    """放置点必须在棋盘有效检测凸包外，避免放下的红块被当成下一块。"""
    if model.corners_robot_mm is None:
        raise RuntimeError("实时棋盘映射尚未建立，不能检查放置区")
    points = np.asarray(model.corners_robot_mm, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(points)
    inside = cv2.pointPolygonTest(
        hull, (float(drop_xy[0]), float(drop_xy[1])), False
    ) >= 0
    return not inside


def write_log(base, path: Path, data: dict):
    base.write_json(path, data)


def install_camera_heartbeat(stream, shared, shared_lock):
    """Track successful frames in the capture thread, independent of CV processing."""
    original_publish = stream.publish

    def publish_with_heartbeat(frame, detail=""):
        now = time.monotonic()
        with shared_lock:
            if frame is None:
                shared["camera_error"] = str(detail)
                shared["camera_error_at"] = now
            else:
                shared["camera_at"] = now
                shared["camera_error"] = None
        # Keep the original one-frame queue and drop-old-frame behavior unchanged.
        original_publish(frame, detail)

    # Instance-level function assignment is intentional: CameraStream._run calls
    # self.publish(frame), so this wrapper receives exactly (frame, detail).
    stream.publish = publish_with_heartbeat


def require_fresh_camera_frame(shared, shared_lock, *, stage, timeout=CAMERA_MOTION_TIMEOUT_S):
    with shared_lock:
        camera_at = float(shared.get("camera_at", 0.0))
        camera_error = shared.get("camera_error")
    age = time.monotonic() - camera_at if camera_at > 0 else float("inf")
    if camera_at <= 0 or age > timeout:
        suffix = f"；最近采集错误：{camera_error}" if camera_error else ""
        age_text = "尚无成功帧" if camera_at <= 0 else f"最近成功帧距今{age:.2f}s"
        raise RuntimeError(
            f"{stage}：相机采集线程{age_text}，超过{timeout:.1f}s保护阈值{suffix}；停止后续动作"
        )


def wait_high_visual_confirmation(shared, shared_lock, stop_event, offset_mm, *, timeout=30.0):
    """Only allow a fresh operator acknowledgement for this high-position discrepancy."""
    print(f"[高位确认] 视觉偏差 {offset_mm:.2f}mm。请目视确认红块未移动、夹爪居中、下降路径无障碍。", flush=True)
    print("[高位确认] 确认后点击相机窗口按 C；30秒内未确认或按Q/Esc则停止。", flush=True)
    deadline = time.monotonic() + timeout
    with shared_lock:
        shared["high_confirm_request"] = {"deadline": deadline, "approved": False}
    try:
        while True:
            if stop_event.is_set():
                raise InterruptedError("操作者请求停止")
            now = time.monotonic()
            if now >= deadline:
                raise RuntimeError("高位人工确认超时；禁止下降")
            require_fresh_camera_frame(shared, shared_lock, stage="高位人工确认")
            with shared_lock:
                req = shared["high_confirm_request"]
                error = shared.get("camera_error")
                vision_at = float(shared.get("vision_at", 0.0))
                approved = req["approved"]
            if error is not None:
                raise RuntimeError(f"高位确认期间相机错误：{error}")
            if approved:
                if vision_at <= 0 or now - vision_at > CAMERA_MOTION_TIMEOUT_S:
                    raise RuntimeError("高位确认时视觉处理已超时；禁止下降")
                if stop_event.is_set():
                    raise InterruptedError("操作者请求停止")
                return
            time.sleep(0.02)
    finally:
        with shared_lock:
            shared["high_confirm_request"] = None


def acknowledge_high_visual_confirmation(shared, shared_lock, stop_event):
    with shared_lock:
        req = shared.get("high_confirm_request")
        if (req is None or req["approved"] or stop_event.is_set()
                or time.monotonic() >= req["deadline"]):
            return False
        req["approved"] = True
        return True


CLOSED_HOLD_STAGES = {"LIFT", "ROTATE_CW90", "PLACE_TO_70", "PLACE_TO_55"}
OPEN_HOLD_STAGES = {"RETREAT", "RETURN_HIGH"}


def execute_stage(base, robot, log, logfile, key, segment,
                  stop_event, shared, shared_lock):
    """复用旧执行器的日志/PRAD保护逻辑，增加循环停止与相机新帧监视。"""
    print(f"\n[阶段开始] {key}，{len(segment)}个细分动作", flush=True)

    for idx, command in enumerate(segment, 1):
        if stop_event.is_set():
            raise InterruptedError("操作者请求停止")

        require_fresh_camera_frame(
            shared, shared_lock, stage=f"{key} 第{idx}步发送前"
        )

        pose = dict(command["pose"])
        if key in CLOSED_HOLD_STAGES or key in OPEN_HOLD_STAGES:
            pose.pop(5, None)

        # 先持久化发送尝试，再调用串口；避免部分发送异常时漏记。
        log["motion_attempted"] = True
        log["attempted_batches"] = log.get("attempted_batches", 0) + 1
        log["last_attempted_stage"] = key
        log["last_attempted_step"] = idx
        log["last_attempted_pose_us"] = pose
        log["last_attempted_servo_ids"] = sorted(pose)
        write_log(base, logfile, log)

        robot.move(pose, command["duration_ms"])
        log["sent_batches"] = log.get("sent_batches", 0) + 1
        log["last_completed_stage"] = key
        log["last_completed_step"] = idx
        write_log(base, logfile, log)

        deadline = time.monotonic() + command["duration_ms"] / 1000.0 + 0.04
        while time.monotonic() < deadline:
            if stop_event.is_set():
                raise InterruptedError("操作者请求停止")
            require_fresh_camera_frame(
                shared, shared_lock, stage=f"{key} 第{idx}步运动期间"
            )
            time.sleep(0.02)

        if idx == len(segment) or idx % 10 == 0:
            print(f"  {idx}/{len(segment)}", flush=True)

    actual = robot.all_positions()
    planned = segment[-1]["pose"]
    all_delta = max(abs(actual[i] - planned[i]) for i in range(6))
    reference = None
    gripper_delta = abs(actual[5] - planned[5])

    if key == "GRIP_CLOSE":
        log["grip_hold_prad_us"] = actual[5]
        checked_delta = max(abs(actual[i] - planned[i]) for i in range(5))

    elif key in CLOSED_HOLD_STAGES:
        reference = log.get("grip_hold_prad_us")
        if reference is None:
            raise RuntimeError("缺少闭爪回读基准，禁止继续抬升/转移")
        gripper_delta = abs(actual[5] - reference)
        checked_delta = max(
            max(abs(actual[i] - planned[i]) for i in range(5)),
            gripper_delta
        )

    elif key == "GRIP_OPEN":
        log["grip_open_prad_us"] = actual[5]
        checked_delta = all_delta

    elif key in OPEN_HOLD_STAGES:
        reference = log.get("grip_open_prad_us")
        if reference is None:
            raise RuntimeError("缺少张爪回读基准，禁止继续撤离")
        gripper_delta = abs(actual[5] - reference)
        checked_delta = max(
            max(abs(actual[i] - planned[i]) for i in range(5)),
            gripper_delta
        )

    else:
        checked_delta = all_delta

    log.setdefault("stage_readback", {})[key] = {
        "PRAD": actual,
        "expected": planned,
        "max_delta_us": all_delta,
        "checked_max_delta_us": checked_delta,
        "gripper_delta_us": gripper_delta,
        "gripper_reference_us": reference,
    }
    write_log(base, logfile, log)

    print(
        f"[阶段回读] {key} 全通道偏差={all_delta}us，"
        f"保护检查偏差={checked_delta}us，005回读={actual[5]}us",
        flush=True
    )
    if checked_delta > READBACK_TOL_US:
        raise RuntimeError(
            f"{key} 受检位置回读偏差过大：{checked_delta}us"
        )


def execute_high_approach(base, robot, log, logfile, high_plan,
                          stop_event, shared, shared_lock):
    """从原厂中位时，复用旧程序已存在的G3/G4+高位对准规划。"""
    commands = high_plan["commands"]
    phases = []
    for command in commands:
        if command["phase"] not in phases:
            phases.append(command["phase"])
    for phase in phases:
        segment = [
            {"pose": item["pose"], "duration_ms": item["duration_ms"]}
            for item in commands if item["phase"] == phase
        ]
        execute_stage(
            base, robot, log, logfile, phase, segment,
            stop_event, shared, shared_lock
        )


def is_neutral_pose(current):
    return all(abs(int(current[i]) - 1500) <= 45 for i in range(6))


def wait_for_target_reacquire(shared, shared_lock, expected_xy, stop_event, *,
                              stage, timeout=TARGET_REACQUIRE_TIMEOUT_S,
                              max_age=1.2, tolerance=TARGET_REACQUIRE_TOL_MM):
    """只收集调用后新拍摄的不同帧；三帧毫米坐标相互距离≤3mm才锁定。
    expected_xy=None：允许任何新位置；否则保持已规划的目标，不重新定位。
    """
    started = time.monotonic()
    deadline = started + timeout
    last_frame = started
    samples = []
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise InterruptedError("操作者请求停止")
        with shared_lock:
            now = time.monotonic()
            frame_at = shared["frame_at"]
            target_at = shared["target_at"]
            latest_xy = shared["xy"]
        if frame_at > last_frame:
            last_frame = frame_at
            if (now - frame_at <= max_age and target_at >= started and
                    now - target_at <= max_age and latest_xy is not None and
                    all(math.isfinite(v) for v in latest_xy)):
                xy = tuple(map(float, latest_xy))
                if expected_xy is not None and math.dist(xy, expected_xy) > tolerance:
                    samples.clear()
                else:
                    if any(math.dist(xy, prev) > tolerance for prev in samples):
                        samples.clear()
                    samples.append(xy)
                    if len(samples) >= 3:
                        print(f"[视觉重新确认] {stage}：X={xy[0]:.2f}, Y={xy[1]:.2f} mm；连续新帧稳定", flush=True)
                        return xy
            else:
                samples.clear()
        time.sleep(0.01)
    raise RuntimeError(f"{stage}等待{timeout:.0f}s未获得稳定且符合保护条件的最新目标；未继续运动")


def validate_locked_target(base, board_corners, target_xy):
    """最终锁定点重新校验取料区域与放料区域，保持原工作区及几何保护。"""
    x, y = target_xy
    if not (math.isfinite(x) and math.isfinite(y) and 145 <= x <= 250 and abs(y) <= 60):
        raise ValueError("新目标超出原安全工作区 X145..250, |Y|<=60mm")
    hull = cv2.convexHull(np.asarray(board_corners, dtype=np.float32).reshape(-1, 1, 2))
    if cv2.pointPolygonTest(hull, (float(x), float(y)), False) < 0:
        raise ValueError("新目标超出棋盘标定凸包")
    drop = base.rotate_clockwise_vision_xy(x, y, ROTATION_DEG)
    if cv2.pointPolygonTest(hull, tuple(map(float, drop)), False) >= 0:
        raise ValueError("新目标对应放置点位于棋盘检测区内")


def build_return_home_segment(high_plan, fast_duration_ms=120):
    """将本轮从初始PRAD到抓取高位的路径倒序，回到本轮真实初始姿态。"""
    commands = high_plan.get("commands") or []
    start_pose = dict(high_plan.get("start_prad") or {})
    end_pose = dict(high_plan.get("end_pose_pwm") or {})
    if len(commands) < 2 or set(start_pose) != set(range(6)) or set(end_pose) != set(range(6)):
        raise RuntimeError("缺少完整的初始姿态/高位进入轨迹，不能规划初始姿态复位")

    # 原轨迹最后一帧就是当前高位姿态；从倒数第二帧开始逆向回放，最后回到原始PRAD。
    # 个别目标坐标下，旧高位轨迹相邻点可能出现36us；复位时自动再细分，严格限制≤35us。
    waypoints = [
        (dict(item["pose"]), min(int(item["duration_ms"]), int(fast_duration_ms)))
        for item in reversed(commands[:-1])
    ]
    waypoints.append((start_pose, int(fast_duration_ms)))

    segment = []
    current = dict(end_pose)
    for waypoint_index, (target, duration_ms) in enumerate(waypoints, 1):
        if set(target) != set(range(6)):
            raise RuntimeError(f"初始姿态复位第{waypoint_index}个路径点不是完整六路PWM")
        delta = max(abs(int(target[i]) - int(current[i])) for i in range(6))
        steps = max(1, math.ceil(delta / 35.0))
        start = dict(current)
        for step in range(1, steps + 1):
            pose = {
                i: int(round(start[i] + (int(target[i]) - start[i]) * step / steps))
                for i in range(6)
            }
            step_delta = max(abs(pose[i] - current[i]) for i in range(6))
            if step_delta > 35:
                raise RuntimeError(
                    f"初始姿态复位第{waypoint_index}个路径点细分后仍变化{step_delta}us"
                )
            segment.append({"pose": pose, "duration_ms": duration_ms})
            current = pose
    if any(int(current[i]) != int(start_pose[i]) for i in range(6)):
        raise RuntimeError("初始姿态复位终点与本轮起始PRAD不一致")
    return segment


def add_return_home_to_plan(plan, high_plan, fast_duration_ms=120):
    """把返回初始PRAD的逆向轨迹接在旧程序RETURN_HIGH之后。"""
    home_segment = build_return_home_segment(high_plan, fast_duration_ms=fast_duration_ms)
    plan["segments"]["RETURN_HOME"] = home_segment
    all_commands = [item for values in plan["segments"].values() for item in values]
    plan["total_batches"] = len(all_commands)
    plan["max_adjacent_pwm_delta_us"] = max(
        (max(abs(a["pose"][i] - b["pose"][i]) for i in range(6))
         for a, b in zip(all_commands, all_commands[1:])), default=0
    )
    plan["home_pose_reference_us"] = dict(high_plan["start_prad"])
    plan["return_home_batches"] = len(home_segment)
    return plan


def run_one_cycle(pick, base, target_xy, previous_xy, cycle_no,
                  stop_event, shared, shared_lock, result_queue, board_corners):
    robot = None
    attempted = False
    logfile = None
    log = {
        "mode": "J1_VISION_CYCLE_V2_0",
        "cycle": cycle_no,
        "target_xy_mm": list(target_xy),
        "target_distance_from_base_mm": round(math.hypot(*target_xy), 3),
        "previous_pick_xy_mm": list(previous_xy) if previous_xy else None,
        "rotation": "CLOCKWISE_90_DEG",
        "rotation_pwm_direction": "DECREASING",
        "status": "CONNECTING",
        "motion_attempted": False,
        "attempted_batches": 0,
        "sent_batches": 0,
        "physical_grasp_verified": False,
        "physical_placement_verified": False,
        "stage_readback": {},
    }

    try:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        logfile = LOG_ROOT / f"cycle_{cycle_no:03d}_{stamp}.json"
        write_log(base, logfile, log)

        # 首次识别只负责触发本轮连接，不作为运动目标。
        log["trigger_xy_mm"] = list(target_xy)

        port = base.find_ch340_port()
        print(f"[连接] {port}，读取六路PRAD", flush=True)
        robot = base.ESP32Link(port)
        first = robot.all_positions()
        second = robot.all_positions()
        if max(abs(first[i] - second[i]) for i in range(6)) > READBACK_START_TOL_US:
            raise RuntimeError("两次PRAD波动超过15us，拒绝运动")
        current = second
        log["initial_prad"] = current
        log["port"] = port
        # 串口打开和两次PRAD回读期间，相机可能出现短暂漏检。
        # 连接完成后重新采样，不限制与触发点或上一轮的距离。
        target_xy = wait_for_target_reacquire(
            shared, shared_lock, None, stop_event, stage="串口连接后锁定新目标"
        )
        validate_locked_target(base, board_corners, target_xy)
        log["target_xy_mm"] = list(target_xy)
        log["target_distance_from_base_mm"] = round(math.hypot(*target_xy), 3)
        write_log(base, logfile, log)

        # 每一轮都必须从已确认的初始姿态开始；不把RETURN_HIGH误当成初始复位。
        if not is_neutral_pose(current):
            raise RuntimeError(
                f"当前PRAD不是已确认的初始姿态：{current}；"
                "请先人工复位到初始姿态，再启动循环"
            )
        # IK、PWM插补和完整抓放/复位轨迹由J1 Studio计算。
        # 控制器在收到Studio播放完成的PASS之前，不允许发送任何运动指令。
        simulation = wait_for_simulation_plan(
            target_xy, current, stop_event, shared, shared_lock,
            timeout=180.0, camera_timeout=CAMERA_MOTION_TIMEOUT_S
        )
        high_plan = simulation["high_plan"]
        plan = simulation["plan"]
        factory_source = simulation.get("source", "Studio规划")
        log["factory_source"] = factory_source
        log["home_pose_reference_us"] = dict(current)
        log["high_approach_plan"] = {
            "commands": len(high_plan["commands"]),
            "end_pose_pwm": high_plan["end_pose_pwm"],
            "max_adjacent_pwm_delta_us": high_plan["max_adjacent_pwm_delta_us"],
        }
        log["simulation_preflight"] = {
            "status": "PASS",
            "request_id": simulation["request_id"],
            "plan_sha256": simulation["plan_sha256"],
            "checks": simulation["checks"],
            "scope": simulation.get("simulation_scope", ""),
        }
        log["status"] = "SIMULATION_PASS_WAITING_TARGET_RECHECK"
        write_log(base, logfile, log)

        # 仿真通过后，再取新帧确认同一锁定点；不允许用新坐标覆盖已仿真计划。
        wait_for_target_reacquire(
            shared, shared_lock, target_xy, stop_event,
            stage="仿真PASS后、首次运动前"
        )
        if stop_event.is_set():
            raise InterruptedError("操作者请求停止")

        log["status"] = "HIGH_APPROACH"
        write_log(base, logfile, log)
        execute_high_approach(
            base, robot, log, logfile, high_plan,
            stop_event, shared, shared_lock
        )
        current = robot.all_positions()
        log["after_high_approach_prad"] = current

        # 实际高位回读必须与仿真计划终点足够接近；不在实机端偷偷重算IK。
        high_delta = max(
            abs(int(current[i]) - int(high_plan["end_pose_pwm"][i]))
            for i in range(6)
        )
        if high_delta > 45:
            raise RuntimeError(
                f"高位实测PRAD与仿真终点偏差{high_delta}us，"
                "超过原IK起点允许的45us；仿真计划作废，禁止下降抓取"
            )

        # 继续运动的第一小步也必须满足原有PWM单步限制。
        first_segment = next(
            (items for items in plan["segments"].values() if items), None
        )
        if first_segment is None:
            raise RuntimeError("仿真抓放计划没有可执行动作")
        first_pose = first_segment[0]["pose"]
        first_delta = max(
            abs(int(current[i]) - int(first_pose[i])) for i in range(6)
        )
        if first_delta > int(pick.MAX_STEP_PWM):
            raise RuntimeError(
                f"高位实测姿态到仿真首个抓取点变化{first_delta}us，"
                f"超过单步限制{pick.MAX_STEP_PWM}us；禁止下降"
            )

        # 固定工位：高位目标仍可见时，只作偏差检查，不改变已仿真的目标。
        with shared_lock:
            live_xy = shared["xy"]
            live_target_at = shared["target_at"]
        if (live_xy is not None and live_target_at > 0 and
                time.monotonic() - live_target_at <= 1.2 and
                all(math.isfinite(v) for v in live_xy)):
            offset_mm = math.dist(live_xy, target_xy)
            log["high_live_xy_mm"] = list(live_xy)
            log["high_visual_offset_mm"] = offset_mm
            if offset_mm > TARGET_REACQUIRE_TOL_MM:
                log["status"] = "HIGH_CONFIRM_REQUIRED"
                log["high_visual_confirmation"] = "PENDING"
                write_log(base, logfile, log)
                wait_high_visual_confirmation(shared, shared_lock, stop_event, offset_mm)
                # Confirmation applies to the locked plan only; re-read the held pose.
                current = robot.all_positions()
                log["after_high_confirmation_prad"] = current
                high_delta = max(abs(int(current[i]) - int(high_plan["end_pose_pwm"][i])) for i in range(6))
                first_delta = max(abs(int(current[i]) - int(first_pose[i])) for i in range(6))
                if high_delta > 45 or first_delta > int(pick.MAX_STEP_PWM):
                    raise RuntimeError("人工确认后高位PRAD或首步变化超限；禁止下降")
                if stop_event.is_set():
                    raise InterruptedError("操作者请求停止")
                require_fresh_camera_frame(shared, shared_lock, stage="人工确认后下降前")
                log["high_visual_confirmation"] = "OPERATOR_CONFIRMED_LOCKED_TARGET"
                print("[高位确认通过] 使用原仿真PWM计划继续下降；未更新锁定坐标。", flush=True)
            write_log(base, logfile, log)

        # 关键：这里不再调用build_cycle_plan。执行Studio返回并已校验哈希的同一份计划。
        log["plan"] = plan
        log["status"] = "READY_TO_PICK"
        write_log(base, logfile, log)

        print(
            f"[循环{cycle_no}] 抓取XY={target_xy}；"
            f"到底座平面距离R={math.hypot(*target_xy):.2f}mm；"
            f"顺时针放置XY={plan['xy_drop_nominal_mm']}；"
            f"动作批次={plan['total_batches']}",
            flush=True
        )

        for key, segment in plan["segments"].items():
            if stop_event.is_set():
                raise InterruptedError("操作者请求停止")
            execute_stage(
                base, robot, log, logfile, key, segment,
                stop_event, shared, shared_lock
            )

        final_prad = robot.all_positions()
        home_reference = high_plan["start_prad"]
        home_delta = max(abs(final_prad[i] - home_reference[i]) for i in range(6))
        log["final_prad"] = final_prad
        log["home_pose_reference_us"] = home_reference
        log["home_pose_readback_max_delta_us"] = home_delta
        if home_delta > READBACK_TOL_US:
            raise RuntimeError(
                f"已发送初始姿态复位，但PRAD与起始姿态偏差{home_delta}us，停止下一轮"
            )
        log["status"] = "COMMANDS_SENT_HOME_READBACK_OK_NOT_PHYSICALLY_VERIFIED"
        log["physical_grasp_verified"] = False
        log["physical_placement_verified"] = False
        write_log(base, logfile, log)

        result_queue.put({
            "type": "done", "ok": True, "cycle": cycle_no,
            "target_xy": list(target_xy), "logfile": str(logfile),
            "final_prad": final_prad,
        })

    except BaseException as exc:
        log["status"] = "STOPPED_OR_FAILED"
        log["stop_reason"] = repr(exc)
        if logfile is not None:
            try:
                write_log(base, logfile, log)
            except Exception:
                pass
        print(f"[循环{cycle_no}停止] {exc}", flush=True)
        if robot is not None and log.get("motion_attempted", False):
            robot.stop()
        result_queue.put({
            "type": "done", "ok": False, "cycle": cycle_no,
            "error": repr(exc), "logfile": str(logfile) if logfile else None,
        })

    finally:
        if robot is not None:
            robot.close()



def run_simulation_only(base, target_xy, cycle_no, stop_event,
                        shared, shared_lock, result_queue, board_corners):
    """Run the Studio preflight path with a synthetic neutral reference only.

    This worker never discovers, opens, reads, or writes a serial port.
    Its 1500-us pose is explicitly a planning reference, not a hardware readback.
    """
    logfile = None
    log = {
        "mode": "J1_SIMULATION_ONLY",
        "cycle": cycle_no,
        "target_xy_mm": list(map(float, target_xy)),
        "status": "SIMULATION_STARTING",
        "serial_connected": False,
        "motion_attempted": False,
        "physical_grasp_verified": False,
        "physical_placement_verified": False,
        "initial_prad_source": "SYNTHETIC_NEUTRAL_REFERENCE_NO_SERIAL_READ",
    }
    try:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        logfile = LOG_ROOT / f"simulation_{cycle_no:03d}_{stamp}.json"
        write_log(base, logfile, log)

        # Reconfirm the same target on fresh camera frames before planning.
        locked_xy = wait_for_target_reacquire(
            shared, shared_lock, target_xy, stop_event,
            stage="纯仿真提交前目标复核"
        )
        validate_locked_target(base, board_corners, locked_xy)

        # This is a virtual reference pose only. No PRAD is read from the arm.
        virtual_home = {i: 1500 for i in range(6)}
        log["target_xy_mm"] = list(locked_xy)
        log["initial_prad_reference_us"] = {str(i): virtual_home[i] for i in range(6)}
        log["status"] = "WAITING_FOR_STUDIO_SIMULATION"
        write_log(base, logfile, log)

        simulation = wait_for_simulation_plan(
            locked_xy, virtual_home, stop_event, shared, shared_lock,
            timeout=180.0, camera_timeout=CAMERA_MOTION_TIMEOUT_S
        )

        # Studio has played the full plan. Confirm the same target still exists;
        # this is diagnostic only and does not authorize any physical movement.
        wait_for_target_reacquire(
            shared, shared_lock, locked_xy, stop_event,
            stage="Studio仿真播放后目标复核"
        )

        log["status"] = "SIMULATION_PASS"
        log["simulation_preflight"] = {
            "status": "PASS",
            "request_id": simulation["request_id"],
            "plan_sha256": simulation["plan_sha256"],
            "checks": simulation["checks"],
            "scope": simulation.get("simulation_scope", ""),
        }
        log["factory_source"] = simulation.get("source", "Studio规划")
        log["high_approach_plan"] = simulation["high_plan"]
        log["plan"] = simulation["plan"]
        log["serial_connected"] = False
        log["motion_attempted"] = False
        write_log(base, logfile, log)

        print(
            f"[纯仿真PASS] XY={locked_xy}；Studio已播放完整轨迹；"
            "未连接COM3，未发送任何舵机指令。",
            flush=True
        )
        result_queue.put({
            "type": "done",
            "ok": True,
            "simulation_only": True,
            "cycle": cycle_no,
            "target_xy": list(locked_xy),
            "logfile": str(logfile),
            "simulation": {
                "request_id": simulation["request_id"],
                "plan_sha256": simulation["plan_sha256"],
                "checks": simulation["checks"],
                "simulation_scope": simulation.get("simulation_scope", ""),
            },
        })

    except BaseException as exc:
        log["status"] = "SIMULATION_FAILED"
        log["stop_reason"] = repr(exc)
        log["serial_connected"] = False
        log["motion_attempted"] = False
        if logfile is not None:
            try:
                write_log(base, logfile, log)
            except Exception:
                pass
        print(f"[纯仿真失败] {exc}；未连接COM3，未发送舵机指令。", flush=True)
        result_queue.put({
            "type": "done",
            "ok": False,
            "simulation_only": True,
            "cycle": cycle_no,
            "error": repr(exc),
            "logfile": str(logfile) if logfile else None,
        })



def dry_run(pick, base, x, y):
    poses, source = base.load_factory_data()
    home = {i: 1500 for i in range(6)}
    high = base.build_high_approach(home, (x, y), poses)
    for item in high["commands"]:
        item["duration_ms"] = min(int(item["duration_ms"]), int(pick.MOVE_MS))
    plan = build_cycle_plan(base, pick, x, y, high["end_pose_pwm"],
                             high_end_pose=high["end_pose_pwm"])
    mismatch = max(abs(int(plan["end_high_pose_us"][i]) - int(high["end_pose_pwm"][i]))
                   for i in range(6))
    if mismatch > READBACK_START_TOL_US:
        raise RuntimeError(f"抓放结束高位与初始进入轨迹终点不一致：{mismatch}us")
    add_return_home_to_plan(plan, high)

    print("========== J1循环V2.0顺时针+初始复位+目标重新确认离线审计 ==========")
    print("[安全] 不打开相机、不连接COM3、不发送运动指令")
    print(f"[快速档] 普通动作{pick.MOVE_MS}ms；夹爪{pick.GRIP_MOVE_MS}ms；PWM单步≤{pick.MAX_STEP_PWM}us")
    print("[初始PRAD参考]", home)
    print("[初始姿态→抓取高位]", len(high["commands"]), "批",
          "最大单步", high["max_adjacent_pwm_delta_us"], "us")
    print("[原厂动作来源]", source)
    print("[抓取坐标]", plan["xy_pick_mm"])
    print("[到底座平面距离R]", plan["xy_pick_distance_from_base_mm"], "mm")
    print("[顺时针90°放置坐标]", plan["xy_drop_nominal_mm"])
    for key, segment in plan["segments"].items():
        ids = sorted(set(i for item in segment for i in item["pose"]))
        print(f"{key:16s} 动作={len(segment):3d} 规划舵机={ids}")
    total = len(high["commands"]) + plan["total_batches"]
    print("[总动作批次含进入与复位]", total)
    print("[最大相邻PWM变化]", plan["max_adjacent_pwm_delta_us"], "us")
    print("[最低名义指尖高度]", plan["min_estimated_finger_tip_z_mm"], "mm")
    print("[复位终点] 本轮开始时的六路PRAD初始姿态")
    print("[完成] 仅离线计算；没有真实舵机指令。")



def _ui_text(canvas, value, xy, *, scale=0.55, color=(225, 232, 240), thickness=1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(canvas, str(value), xy, font, scale, color, thickness, cv2.LINE_AA)


def _wrap_ui_text(value, width=34, max_lines=3):
    words = str(value).split()
    lines, line = [], ""
    for word in words:
        candidate = word if not line else line + " " + word
        if len(candidate) > width and line:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines[:max_lines]


def render_dashboard(frame, result, model, camera_index, state, cycle_count,
                     message, mode, motion_active, debug=False):
    """简洁仪表盘：默认只显示目标框与关键状态，调试图层按D切换。"""
    bg = (18, 22, 29)
    panel = (27, 33, 43)
    panel2 = (35, 43, 55)
    white = (235, 240, 246)
    muted = (145, 158, 174)
    green = (74, 214, 139)
    amber = (0, 190, 255)
    red = (70, 80, 245)
    accent = (220, 160, 70)

    if frame is None:
        video = np.zeros((720, 1280, 3), dtype=np.uint8)
        _ui_text(video, "WAITING FOR CAMERA FRAME", (40, 70), scale=0.9, color=muted)
    else:
        video = frame.copy()
    vh, vw = video.shape[:2]
    side_w, top_h, bottom_h = 360, 58, 42
    canvas = np.full((top_h + vh + bottom_h, vw + side_w, 3), bg, dtype=np.uint8)

    # 视频区：只保留红块检测框；完整棋盘调试信息默认隐藏。
    if debug and model.hull is not None:
        hull = np.rint(model.hull).astype(np.int32)
        cv2.polylines(video, [hull], True, (210, 150, 45), 2, cv2.LINE_AA)
        if model.corners_px is not None:
            for pt in model.corners_px:
                cv2.circle(video, tuple(np.rint(pt).astype(int)), 2, (210, 150, 45), -1)

    if result.status in ("target", "target_pending") and result.box_xywh is not None:
        x, y, w, h = result.box_xywh
        color = green if result.status == "target" else amber
        cv2.rectangle(video, (x, y), (x + w - 1, y + h - 1), color, 2, cv2.LINE_AA)
        if result.uv_px is not None:
            cv2.drawMarker(video, (round(result.uv_px[0]), round(result.uv_px[1])),
                           color, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)

    # 顶栏
    cv2.rectangle(canvas, (0, 0), (vw + side_w, top_h), panel, -1)
    _ui_text(canvas, "J1", (22, 38), scale=0.9, color=green, thickness=2, font=cv2.FONT_HERSHEY_DUPLEX)
    _ui_text(canvas, "VISION PICK & PLACE", (70, 36), scale=0.62, color=white, thickness=1)
    mode_label = "AUTO CYCLE" if mode == "AUTO" else ("SIMULATION ONLY" if mode == "SIMULATION ONLY" else "PREVIEW ONLY")
    mode_color = green if mode == "AUTO" else accent
    cv2.rectangle(canvas, (vw + side_w - 175, 14), (vw + side_w - 18, 44), mode_color, -1)
    _ui_text(canvas, mode_label, (vw + side_w - 163, 35), scale=0.48, color=(18, 22, 29), thickness=2)

    # 视频画面
    canvas[top_h:top_h + vh, 0:vw] = video
    cv2.rectangle(canvas, (12, top_h + 10), (220, top_h + 39), (18, 22, 29), -1)
    _ui_text(canvas, f"CAMERA {camera_index}  |  LIVE", (22, top_h + 30), scale=0.42, color=white)

    # 右侧信息面板
    sx = vw
    cv2.rectangle(canvas, (sx, top_h), (vw + side_w, top_h + vh), panel, -1)
    _ui_text(canvas, "SYSTEM STATUS", (sx + 24, top_h + 34), scale=0.48, color=muted, thickness=1)

    state_labels = {
        "WAIT_BOARD": ("CALIBRATING", amber),
        "WAIT_TARGET": ("WAITING FOR TARGET", green),
        "PREVIEW_ONLY": ("TARGET DETECTED", amber),
        "SIMULATING": ("STUDIO SIMULATING", amber),
        "SIMULATION_PASS": ("SIMULATION PASS", green),
        "SIMULATION_FAILED": ("SIMULATION FAILED", red),
        "EXECUTING": ("EXECUTING CYCLE", green),
        "HIGH_CONFIRM": ("CHECK ALIGNMENT", amber),
        "WAIT_CLEAR": ("WAITING NEXT BLOCK", green),
        "STOPPING": ("STOPPING", amber),
        "STOPPED": ("STOPPED", red),
        "DONE": ("COMPLETED", green),
    }
    label, state_color = state_labels.get(state, (state.replace("_", " "), muted))
    cv2.rectangle(canvas, (sx + 20, top_h + 52), (sx + side_w - 20, top_h + 96), panel2, -1)
    cv2.circle(canvas, (sx + 40, top_h + 74), 7, state_color, -1, cv2.LINE_AA)
    _ui_text(canvas, label, (sx + 58, top_h + 81), scale=0.52, color=white, thickness=1)

    # 坐标卡片
    card_y = top_h + 118
    cv2.rectangle(canvas, (sx + 20, card_y), (sx + side_w - 20, card_y + 170), panel2, -1)
    _ui_text(canvas, "TARGET POSITION / BASE DISTANCE", (sx + 36, card_y + 28), scale=0.42, color=muted)
    if result.status == "target" and result.robot_xy_mm is not None:
        tx, ty = result.robot_xy_mm
        radial_mm = math.hypot(tx, ty)
        _ui_text(canvas, f"X  {tx:7.2f} mm", (sx + 36, card_y + 70), scale=0.72, color=green, thickness=2)
        _ui_text(canvas, f"Y  {ty:7.2f} mm", (sx + 36, card_y + 112), scale=0.72, color=green, thickness=2)
        _ui_text(canvas, f"R  {radial_mm:7.2f} mm", (sx + 36, card_y + 154), scale=0.72, color=green, thickness=2)
    elif result.status == "target_pending":
        _ui_text(canvas, "STABILIZING...", (sx + 36, card_y + 100), scale=0.65, color=amber, thickness=1)
    else:
        _ui_text(canvas, "X  --.-- mm", (sx + 36, card_y + 70), scale=0.68, color=muted)
        _ui_text(canvas, "Y  --.-- mm", (sx + 36, card_y + 112), scale=0.68, color=muted)
        _ui_text(canvas, "R  --.-- mm", (sx + 36, card_y + 154), scale=0.68, color=muted)

    # 循环计数与状态
    cy = card_y + 190
    cv2.rectangle(canvas, (sx + 20, cy), (sx + side_w - 20, cy + 92), panel2, -1)
    _ui_text(canvas, "CYCLES EXECUTED", (sx + 36, cy + 27), scale=0.44, color=muted)
    _ui_text(canvas, f"{cycle_count:03d}", (sx + 36, cy + 74), scale=1.05, color=white, thickness=2, font=cv2.FONT_HERSHEY_DUPLEX)
    board_label = "MAPPING READY" if model.ready else "NOT READY"
    robot_label = "HOLD" if state == "HIGH_CONFIRM" else ("NOT CONNECTED" if mode == "SIMULATION ONLY" else ("MOVING" if motion_active else "IDLE"))
    _ui_text(canvas, f"BOARD   {board_label}", (sx + 190, cy + 48), scale=0.43, color=green if model.ready else amber)
    _ui_text(canvas, f"ROBOT   {robot_label}", (sx + 190, cy + 73), scale=0.43, color=amber if motion_active else muted)

    # 当前提示使用固定英文短句，避免OpenCV默认字体无法显示中文。
    my = cy + 118
    _ui_text(canvas, "CURRENT ACTION", (sx + 24, my), scale=0.44, color=muted)
    action_text = {
        "WAIT_BOARD": "Show the full checkerboard once at startup.",
        "WAIT_TARGET": "Ready. Waiting for a stable red cube.",
        "PREVIEW_ONLY": "Target detected. Preview only; no robot motion.",
        "SIMULATING": "J1 Studio is calculating and playing the full trajectory.",
        "SIMULATION_PASS": "Studio PASS. No serial connection or robot commands were used.",
        "SIMULATION_FAILED": "Studio simulation failed. No robot commands were sent.",
        "EXECUTING": "Pick -> lift -> CW 90 -> place -> reset.",
        "HIGH_CONFIRM": "Cube still aligned? Check clearance; press C. Q stops.",
        "WAIT_CLEAR": "Clear the pickup zone before the next cycle.",
        "STOPPING": "Stopping motion commands. Check the robot.",
        "STOPPED": "Cycle stopped. Inspect the robot before restart.",
        "DONE": "Cycle limit reached.",
    }.get(state, "Camera live. Waiting for the next state.")
    for i, line in enumerate(_wrap_ui_text(action_text, width=34, max_lines=3)):
        _ui_text(canvas, line, (sx + 24, my + 28 + i * 24), scale=0.43, color=white)

    # 底栏
    by = top_h + vh
    cv2.rectangle(canvas, (0, by), (vw + side_w, by + bottom_h), (13, 16, 22), -1)
    _ui_text(canvas, "Q / ESC  STOP", (18, by + 27), scale=0.43, color=white)
    _ui_text(canvas, "R  RE-CALIBRATE", (190, by + 27), scale=0.43, color=muted)
    _ui_text(canvas, "D  DEBUG OVERLAY", (400, by + 27), scale=0.43, color=muted)
    _ui_text(canvas, "J1 CYCLE V2.0", (vw + side_w - 145, by + 27), scale=0.4, color=muted)
    return canvas


def run_camera_loop(args, pick, base):
    if args.simulate_only:
        print("\n[纯仿真模式] 只读取相机坐标；使用六路1500us虚拟初始姿态；不连接COM3、不读取PRAD、不发送舵机指令。")
        print("[仿真流程] 相机锁定XY → J1 Studio计算IK/PWM → 播放完整抓放/复位轨迹 → 返回PASS/FAIL。")
    if args.execute:
        print("\n[自动循环安全确认]")
        print("[坐标来源] 每轮由相机实时识别红块XY；J1 Studio负责IK/PWM规划与轨迹仿真。")
        print("[运动门禁] Studio完整播放并PASS后，控制器才执行仿真返回的同一份计划。")
        print("[速度档] 普通动作120ms；夹爪280ms；每步PWM≤40us；六路PRAD优先批量回读。")
        print("自动循环：抓取→抬升→顺时针90°→放置→松爪→撤离→初始复位→重新识别下一块。")
        print("→Z55放置→撤离→回到本轮启动时的六路PRAD初始姿态→重新识别下一块。")
        print("每轮按实时XY重新规划；按Q/Esc停止，物理急停必须可触及。")
        answer = input("确认已清空机械臂周围、红块和放置区无障碍？输入 YES 启用：").strip().upper()
        if answer != "YES":
            print("[取消] 未启用真实运动。")
            return 1

    saved = base.PlanarCalibration.from_file()
    model = base.LiveBoardCalibration(saved.width, saved.height)

    run_prefix = "simulation_" if args.simulate_only else ("preview_" if not args.execute else "auto_")
    run_dir = LOG_ROOT / (run_prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=False)
    stream = base.CameraStream(args.camera, model.width, model.height, args.backend)
    metadata = {
        "mode": "SIMULATION_ONLY" if args.simulate_only else ("AUTO_CYCLE" if args.execute else "CAMERA_PREVIEW_ONLY"),
        "camera": args.camera,
        "backend": args.backend,
        "required_frame_size_px": [model.width, model.height],
        "board_pattern": list(base.BOARD_PATTERN),
        "board_square_mm": base.BOARD_SQUARE_MM,
        "board_center_base_xy_mm": list(base.BOARD_CENTER_BASE_MM),
        "pick_z_mm": PICK_Z_MM,
        "place_z_mm": PLACE_Z_MM,
        "rotation": "CLOCKWISE_90_DEG",
        "distance_definition": "planar radial distance from robot base center: sqrt(X^2 + Y^2), not camera-to-object range",
        "dynamic_pick_coordinates": True,
        "motion_gate": "J1_STUDIO_SIMULATION_PASS_REQUIRED",
        "ik_plan_owner": "J1_STUDIO",
        "camera_watchdog": "capture-thread successful-frame heartbeat; 2.0s; independent of vision processing",
        "max_cycles": args.max_cycles,
        "physical_grasp_verified": False,
        "physical_placement_verified": False,
    }
    base.write_json(run_dir / "run_metadata.json", metadata)

    shared = {
        # frame_at: timestamp of a frame processed by the vision/main thread;
        # camera_at: successful frame publication from the independent capture thread.
        "frame_at": 0.0,
        "camera_at": 0.0,
        "vision_at": 0.0,
        "target_at": 0.0,
        "xy": None,
        "camera_error": None,
        "camera_error_at": 0.0,
        "high_confirm_request": None,
    }
    shared_lock = threading.Lock()
    install_camera_heartbeat(stream, shared, shared_lock)
    stream.start()
    stop_event = threading.Event()
    result_queue = queue.Queue()

    motion_thread = None
    motion_active = False
    shutdown_requested = False
    cycle_count = 0
    last_pick_xy = None
    clear_frames = 0
    state = "WAIT_BOARD"
    message = "请完整露出棋盘格，等待实时标定"
    last_raw = None
    captured_at = None
    result = base.Measurement("waiting", detail="等待相机启动")
    last_state_log = 0.0
    calibration_saved = False
    debug_overlay = False

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, model.width + 360, model.height + 100)
    print(f"[相机] 启动索引{args.camera}，要求{model.width}x{model.height}")
    print("[提示] 先让棋盘格完整可见；标定完成后再放入红块。")
    print("[循环] 每轮复位后等待抓取区清空12帧，再用相机重新识别红块并计算XY。")
    print("[按键] R重新识别棋盘格；D切换诊断图层；Q/Esc停止。纯仿真模式不会连接机械臂。")
    started = time.monotonic()

    try:
        while True:
            packet = None
            try:
                packet = stream.packets.get(timeout=0.04)
            except queue.Empty:
                pass

            if packet is not None:
                captured_at, last_raw, camera_error = packet
                if last_raw is None:
                    result = base.Measurement("camera_error", detail=camera_error)
                    if motion_active:
                        stop_event.set()
                        message = "相机错误：已请求停止后续运动"
                else:
                    result = base.measure_frame(last_raw, model)
                    result = base.fresh_measurement(
                        result, captured_at, now=time.monotonic(),
                        timeout=args.stale_timeout
                    )
                    if model.ready and state == "WAIT_BOARD":
                        state = "WAIT_TARGET"
                        message = "棋盘格实时标定完成，等待稳定红块"
                    if model.ready and not calibration_saved:
                        base.write_json(run_dir / "live_board_calibration.json", model.as_dict())
                        if last_raw is not None:
                            ok, encoded = cv2.imencode(".png", last_raw)
                            if ok:
                                (run_dir / "startup_raw.png").write_bytes(encoded.tobytes())
                        metadata["live_board_fit_rms_mm"] = model.rms_mm
                        calibration_saved = True
                    with shared_lock:
                        shared["frame_at"] = captured_at
                        if result.status == "target" and result.robot_xy_mm is not None:
                            shared["xy"] = tuple(result.robot_xy_mm)
                            shared["target_at"] = time.monotonic()
                        else:
                            shared["xy"] = None

                    if result.status == "target" and result.robot_xy_mm is not None:
                        # 旧相机检测器已经内置连续3帧稳定判断；不再叠加第二套3帧毫米阈值。
                        center = tuple(map(float, result.robot_xy_mm))
                        if not motion_active and state == "WAIT_TARGET":
                            drop = base.rotate_clockwise_vision_xy(
                                center[0], center[1], ROTATION_DEG
                            )
                            if not args.execute and not drop_is_outside_board_hull(base, model, drop):
                                state = "STOPPED"
                                message = (
                                    "放置点落在棋盘有效检测区域内；为避免下一轮误识别已放置方块，停止自动执行"
                                )
                                print(f"[停止原因] {message}", flush=True)
                            elif args.simulate_only:
                                state = "SIMULATING"
                                distance_mm = math.hypot(center[0], center[1])
                                print(
                                    f"[纯仿真目标] X={center[0]:.2f}, Y={center[1]:.2f} mm；"
                                    f"底座平面距离R={distance_mm:.2f} mm",
                                    flush=True
                                )
                                message = (
                                    f"目标锁定 X={center[0]:.2f}, Y={center[1]:.2f} mm；"
                                    "提交J1 Studio纯仿真，不连接机械臂"
                                )
                                stop_event.clear()
                                motion_active = True
                                motion_thread = threading.Thread(
                                    target=run_simulation_only,
                                    args=(
                                        base, center, cycle_count + 1, stop_event,
                                        shared, shared_lock, result_queue,
                                        model.corners_robot_mm.copy()
                                    ),
                                    daemon=True,
                                    name="j1-simulation-only"
                                )
                                motion_thread.start()
                            elif args.execute:
                                state = "EXECUTING"
                                distance_mm = math.hypot(center[0], center[1])
                                print(
                                    f"[新目标放行] 第{cycle_count+1}轮实时坐标 "
                                    f"X={center[0]:.2f}, Y={center[1]:.2f} mm；"
                                    "不与上一轮坐标比较",
                                    flush=True
                                )
                                message = (
                                    f"目标触发 X={center[0]:.2f}, Y={center[1]:.2f} mm；"
                                    f"底座平面距离 R={distance_mm:.2f} mm；"
                                    f"执行第{cycle_count+1}轮"
                                )
                                stop_event.clear()
                                motion_active = True
                                motion_thread = threading.Thread(
                                    target=run_one_cycle,
                                    args=(
                                        pick, base, center, last_pick_xy,
                                        cycle_count + 1, stop_event,
                                        shared, shared_lock, result_queue,
                                        model.corners_robot_mm.copy()
                                    ),
                                    daemon=True,
                                    name="j1-auto-cycle"
                                )
                                motion_thread.start()
                            else:
                                state = "PREVIEW_ONLY"
                                message = (
                                    f"目标已锁定：X={center[0]:.2f}, Y={center[1]:.2f} mm；"
                                    "预览模式不会驱动机械臂"
                                )
                        elif not motion_active and state == "WAIT_CLEAR":
                            clear_frames = 0
                            message = "目标仍在抓取区，保持锁定，避免重复抓取"
                    elif not motion_active and state == "WAIT_CLEAR":
                        if result.status == "target_pending":
                            clear_frames = 0
                        elif result.status == "no_target":
                            clear_frames += 1
                            if clear_frames >= TARGET_CLEAR_FRAMES:
                                state = "WAIT_TARGET"
                                clear_frames = 0
                                message = "抓取区已清空，等待下一块红色方块"

            if packet is not None:
                # Updated only after the main thread has finished handling this packet.
                with shared_lock:
                    shared["vision_at"] = time.monotonic()

            # 处理运动线程完成事件。
            try:
                while True:
                    event = result_queue.get_nowait()
                    if event.get("type") == "done":
                        motion_active = False
                        if event.get("ok") and event.get("simulation_only"):
                            cycle_count += 1
                            state = "SIMULATION_PASS"
                            sim = event.get("simulation") or {}
                            message = (
                                "J1 Studio完整轨迹仿真PASS；未连接COM3，"
                                "未读取真实PRAD，未发送舵机指令。"
                            )
                            print(
                                f"[纯仿真完成] PASS；SHA256={str(sim.get('plan_sha256', ''))[:16]}…；"
                                f"记录={event.get('logfile')}",
                                flush=True
                            )
                        elif event.get("ok"):
                            cycle_count += 1
                            last_pick_xy = tuple(event["target_xy"])
                            state = "WAIT_CLEAR"
                            clear_frames = 0
                            message = (
                                f"第{cycle_count}轮已回到初始PRAD；"
                                "等待抓取区清空12帧，再重新识别并计算坐标。"
                                "夹取和放置仍需目视确认。"
                            )
                            print(f"[循环完成] {event.get('logfile')}", flush=True)
                            if args.max_cycles > 0 and cycle_count >= args.max_cycles:
                                state = "DONE"
                                message = f"达到设定轮数{args.max_cycles}，自动循环结束"
                        else:
                            state = "SIMULATION_FAILED" if event.get("simulation_only") else "STOPPED"
                            message = f"仿真失败/停止：{event.get('error')}" if event.get("simulation_only") else f"循环失败/停止：{event.get('error')}"
                            print(f"[循环失败] {event.get('logfile')}", flush=True)
            except queue.Empty:
                pass

            # 简洁仪表盘：默认隐藏棋盘角点、凸包和标定诊断细节。
            with shared_lock:
                req = shared.get("high_confirm_request")
                awaiting_high_confirm = req is not None and not req["approved"]
            display_state = "HIGH_CONFIRM" if awaiting_high_confirm and state == "EXECUTING" else state
            image = render_dashboard(
                last_raw, result, model, args.camera, display_state, cycle_count,
                message, "AUTO" if args.execute else ("SIMULATION ONLY" if args.simulate_only else "PREVIEW"),
                motion_active, debug=debug_overlay
            )
            cv2.imshow(WINDOW_NAME, image)

            now = time.monotonic()
            if now - last_state_log >= 1.0:
                with shared_lock:
                    camera_at = float(shared.get("camera_at", 0.0))
                    vision_at = float(shared.get("vision_at", 0.0))
                    camera_error = shared.get("camera_error")
                state_data = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "state": state,
                    "cycle_count": cycle_count,
                    "measurement": result.as_dict(),
                    "target_distance_from_base_mm": (
                        round(math.hypot(*result.robot_xy_mm), 3)
                        if result.status == "target" and result.robot_xy_mm is not None
                        else None
                    ),
                    "message": message,
                    "last_pick_xy_mm": list(last_pick_xy) if last_pick_xy else None,
                    "live_board_rms_mm": model.rms_mm,
                    "motion_active": motion_active,
                    "camera_frame_age_s": (round(max(0.0, now - camera_at), 3) if camera_at > 0 else None),
                    "vision_update_age_s": (round(max(0.0, now - vision_at), 3) if vision_at > 0 else None),
                    "camera_error": camera_error,
                }
                base.write_json(run_dir / "latest_state.json", state_data)
                last_state_log = now

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                shutdown_requested = True
                if motion_active:
                    stop_event.set()
                    state = "STOPPING"
                    message = "已请求停止；等待当前串口动作中止"
                else:
                    break
            elif key in (ord("c"), ord("C")):
                if args.execute and motion_active and state == "EXECUTING":
                    acknowledge_high_visual_confirmation(shared, shared_lock, stop_event)
            elif key in (ord("r"), ord("R")):
                if motion_active:
                    stop_event.set()
                    message = "运动中禁止重新标定；已请求停止后续动作"
                else:
                    model.reset()
                    clear_frames = 0
                    with shared_lock:
                        shared["xy"] = None
                        shared["target_at"] = 0.0
                    state = "WAIT_BOARD"
                    message = "临时棋盘映射已清除；请完整露出棋盘格"
            elif key in (ord("d"), ord("D")):
                debug_overlay = not debug_overlay
                message = "诊断图层已开启" if debug_overlay else "诊断图层已隐藏"

            if state in ("STOPPED", "DONE", "SIMULATION_PASS", "SIMULATION_FAILED") and not motion_active:
                # 保留窗口供操作者查看最终状态；按Q退出。
                pass

            if shutdown_requested and not motion_active:
                break

            if not stream.thread.is_alive() and result.status != "camera_error":
                result = base.Measurement("camera_error", detail="相机采集线程已退出")
                if motion_active:
                    stop_event.set()

            if time.monotonic() - started > CAMERA_START_TIMEOUT_S and not model.ready:
                message = "30秒内未识别完整棋盘格；请移走红块、完整露出棋盘格后按R重启程序"
                state = "WAIT_BOARD"

    finally:
        if motion_active:
            stop_event.set()
            if motion_thread is not None:
                motion_thread.join(timeout=5.0)
        stream.stop()
        stream.thread.join(timeout=1.0)
        cv2.destroyAllWindows()
        metadata.update({
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "cycles_completed": cycle_count,
            "last_pick_xy_mm": list(last_pick_xy) if last_pick_xy else None,
            "final_state": state,
            "live_board_fit_rms_mm": model.rms_mm,
        })
        base.write_json(run_dir / "run_metadata.json", metadata)
        print(f"[记录目录] {run_dir}", flush=True)

    return 0


def main():
    if sys.stdout is not None:
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("dshow", "msmf"), default="dshow")
    parser.add_argument("--stale-timeout", type=float, default=0.75)
    parser.add_argument("--execute", action="store_true",
                        help="启用真实循环动作；必须在控制台输入YES")
    parser.add_argument("--simulate-only", action="store_true",
                        help="纯仿真：相机锁定目标并提交J1 Studio播放；不连接串口、不读取PRAD、不发送舵机指令")
    parser.add_argument("--dry-run", action="store_true",
                        help="离线审计路径；不打开相机、不连接串口")
    parser.add_argument("--x", type=float, default=None,
                        help="仅用于--dry-run的模拟抓取点X；实机执行不读取此参数")
    parser.add_argument("--y", type=float, default=None,
                        help="仅用于--dry-run的模拟抓取点Y；实机执行不读取此参数")
    parser.add_argument("--max-cycles", type=int, default=0,
                        help="最多循环次数；0表示持续循环（默认），按Q停止")
    args = parser.parse_args()

    if args.camera < 0 or args.stale_timeout <= 0 or args.max_cycles < 0:
        parser.error("相机索引/超时/循环次数参数无效")
    if args.dry_run and (args.execute or args.simulate_only):
        parser.error("--dry-run 不能与 --execute / --simulate-only 同时使用")
    if args.execute and args.simulate_only:
        parser.error("--execute 与 --simulate-only 不能同时使用")

    pick, base = load_existing()

    if args.dry_run:
        if args.x is None or args.y is None:
            parser.error("--dry-run必须显式提供--x和--y；实机--execute使用相机实时识别坐标")
        dry_run(pick, base, args.x, args.y)
        return 0

    return run_camera_loop(args, pick, base)


if __name__ == "__main__":
    raise SystemExit(main())
