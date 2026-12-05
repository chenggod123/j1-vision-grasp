# -*- coding: utf-8 -*-
"""Fail-closed file handshake between the J1 controller and J1 Studio.

The Studio computes the plan, plays its kinematic preview, and returns the exact
plan object. The controller never falls back to its own planner when the gate
is unavailable or fails.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime" / "preflight"
SCHEMA = 1


def _canonical(value) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False
    )


def plan_digest(high_plan, plan, checks=None) -> str:
    payload = {"high_plan": high_plan, "plan": plan}
    if checks is not None:
        payload["checks"] = checks
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8"
    )
    os.replace(tmp, path)


def _restore_pose_keys(mapping):
    if not isinstance(mapping, dict):
        raise ValueError("姿态数据不是对象")
    try:
        restored = {int(k): int(v) for k, v in mapping.items()}
    except (TypeError, ValueError):
        raise ValueError("姿态数据包含非法舵机编号或PWM") from None
    if set(restored) != set(range(6)):
        raise ValueError("姿态数据必须包含000～005六路舵机")
    return restored


def _restore_plan_keys(high_plan, plan):
    high = dict(high_plan)
    high["start_prad"] = _restore_pose_keys(high["start_prad"])
    high["end_pose_pwm"] = _restore_pose_keys(high["end_pose_pwm"])
    high["commands"] = [
        {**item, "pose": _restore_pose_keys(item["pose"])}
        for item in high["commands"]
    ]

    result = dict(plan)
    for key in ("start_prad_us", "end_high_pose_us", "home_pose_reference_us"):
        if isinstance(result.get(key), dict):
            result[key] = _restore_pose_keys(result[key])
    result["segments"] = {
        stage: [
            {**item, "pose": _restore_pose_keys(item["pose"])}
            for item in items
        ]
        for stage, items in result["segments"].items()
    }
    return high, result


def _validate_returned_plan(response, expected_xy, expected_home):
    if response.get("schema") != SCHEMA:
        raise RuntimeError("仿真响应协议版本不匹配")
    if response.get("status") != "PASS":
        raise RuntimeError("仿真未通过：" + str(response.get("error") or "未提供原因"))

    high_raw = response.get("high_plan")
    plan_raw = response.get("plan")
    if not isinstance(high_raw, dict) or not isinstance(plan_raw, dict):
        raise RuntimeError("仿真没有返回完整运动计划")

    checks = response.get("checks")
    if not isinstance(checks, dict) or checks.get("pass") is not True:
        raise RuntimeError("仿真检查结果缺失或未通过")
    expected_digest = plan_digest(high_raw, plan_raw, checks)
    if response.get("plan_sha256") != expected_digest:
        raise RuntimeError("仿真计划SHA256校验失败，拒绝执行")

    high, plan = _restore_plan_keys(high_raw, plan_raw)
    xy = [float(v) for v in expected_xy]
    if len(high.get("target_xy_mm", [])) != 2 or any(
        abs(float(a) - float(b)) > 1e-6
        for a, b in zip(high["target_xy_mm"], xy)
    ):
        raise RuntimeError("仿真高位轨迹目标与本轮锁定坐标不一致")
    if len(plan.get("xy_pick_mm", [])) != 2 or any(
        abs(float(a) - float(b)) > 1e-6
        for a, b in zip(plan["xy_pick_mm"], xy)
    ):
        raise RuntimeError("仿真抓取轨迹目标与本轮锁定坐标不一致")

    if high["start_prad"] != {i: int(expected_home[i]) for i in range(6)}:
        raise RuntimeError("仿真计划的初始PRAD与机械臂本轮回读不一致")
    if plan.get("start_prad_us") != high["end_pose_pwm"]:
        raise RuntimeError("仿真抓放计划起点与高位轨迹终点不一致")
    if plan.get("end_high_pose_us") != high["end_pose_pwm"]:
        raise RuntimeError("仿真抓放轨迹结束高位与高位进入终点不一致")
    if plan.get("home_pose_reference_us") != {i: int(expected_home[i]) for i in range(6)}:
        raise RuntimeError("仿真复位参考姿态与本轮初始PRAD不一致")

    commands = high.get("commands")
    segments = plan.get("segments")
    if not commands or not isinstance(segments, dict) or not segments:
        raise RuntimeError("仿真轨迹为空")
    if "RETURN_HOME" not in segments or not segments["RETURN_HOME"]:
        raise RuntimeError("仿真轨迹缺少初始姿态复位段")

    for item in commands:
        pose = item["pose"]
        if any(not 650 <= pose[i] <= 2350 for i in range(6)):
            raise RuntimeError("仿真高位轨迹PWM超出软件保护范围")
        if int(item.get("duration_ms", 0)) <= 0:
            raise RuntimeError("仿真高位轨迹动作时间无效")
    for stage, items in segments.items():
        if not items:
            raise RuntimeError(f"仿真阶段{stage}没有动作")
        for item in items:
            pose = item["pose"]
            if any(not 650 <= pose[i] <= 2350 for i in range(6)):
                raise RuntimeError(f"仿真阶段{stage}的PWM超出软件保护范围")
            if int(item.get("duration_ms", 0)) <= 0:
                raise RuntimeError(f"仿真阶段{stage}的动作时间无效")

    final_home = segments["RETURN_HOME"][-1]["pose"]
    if final_home != {i: int(expected_home[i]) for i in range(6)}:
        raise RuntimeError("仿真复位终点不等于本轮初始PRAD")

    return high, plan


def wait_for_simulation_plan(
    target_xy,
    initial_prad,
    stop_event,
    shared=None,
    shared_lock=None,
    *,
    timeout=180.0,
    camera_timeout=2.0,
):
    """Submit a live target and wait for Studio's simulated, approved plan.

    This function fails closed: timeout, camera staleness, cancellation, malformed
    response, or simulation failure all raise before any robot motion is sent.
    """
    RUNTIME.mkdir(parents=True, exist_ok=True)
    request_id = uuid.uuid4().hex
    request_path = RUNTIME / f"{request_id}.request.json"
    response_path = RUNTIME / f"{request_id}.response.json"
    cancel_path = RUNTIME / f"{request_id}.cancel"

    home = {i: int(initial_prad[i]) for i in range(6)}
    xy = [float(target_xy[0]), float(target_xy[1])]
    request = {
        "schema": SCHEMA,
        "request_id": request_id,
        "target_xy_mm": xy,
        "initial_prad_us": {str(i): home[i] for i in range(6)},
        "created_at_unix": time.time(),
    }
    write_json_atomic(request_path, request)
    print(
        f"[仿真门禁] 已提交本轮目标XY={xy}；等待J1 Studio计算IK、播放轨迹并返回PASS",
        flush=True
    )

    deadline = time.monotonic() + float(timeout)
    try:
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                cancel_path.write_text("controller stop requested", encoding="utf-8")
                raise InterruptedError("操作者请求停止；仿真门禁取消，未发送运动指令")

            if shared is not None and shared_lock is not None:
                with shared_lock:
                    camera_at = float(shared.get("camera_at", 0.0))
                    camera_error = shared.get("camera_error")
                if camera_at <= 0 or time.monotonic() - camera_at > camera_timeout:
                    cancel_path.write_text("camera stale", encoding="utf-8")
                    detail = f"；最近采集错误：{camera_error}" if camera_error else ""
                    raise RuntimeError(
                        "等待仿真期间相机采集线程超过允许时间没有成功帧"
                        f"{detail}；未发送运动指令"
                    )

            if cancel_path.exists():
                raise InterruptedError("本轮仿真请求已取消；未发送运动指令")

            if response_path.is_file():
                try:
                    response = json.loads(response_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"读取仿真结果失败：{exc}") from exc
                if response.get("request_id") != request_id:
                    raise RuntimeError("仿真响应ID不匹配")
                high, plan = _validate_returned_plan(response, xy, home)
                print(
                    f"[仿真门禁PASS] SHA256={response['plan_sha256'][:16]}…；"
                    "控制器将执行仿真返回的同一份PWM计划",
                    flush=True
                )
                return {
                    "request_id": request_id,
                    "plan_sha256": response["plan_sha256"],
                    "checks": response["checks"],
                    "high_plan": high,
                    "plan": plan,
                    "source": response.get("source", "Studio规划"),
                    "simulation_scope": response.get("simulation_scope", ""),
                }
            time.sleep(0.05)

        cancel_path.write_text("simulation gate timeout", encoding="utf-8")
        raise TimeoutError(
            f"等待J1 Studio仿真PASS超过{timeout:.0f}s；未发送任何运动指令"
        )
    finally:
        # Keep request/response/cancel files as an auditable per-cycle record.
        pass
