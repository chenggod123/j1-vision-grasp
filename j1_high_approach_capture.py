# -*- coding: utf-8 -*-
import importlib.util
import sys, time, math, queue, threading, os
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

loop = load("j1_capture_loop", ROOT / "j1_loop_fixed_target.py")
pick, base = loop.load_existing()

EXPECTED_XY = (173.50494384765625, -41.18025588989258)
TOLERANCE_MM = 5.0

saved = base.PlanarCalibration.from_file()
model = base.LiveBoardCalibration(saved.width, saved.height)
stream = base.CameraStream(0, model.width, model.height, "dshow")

lock = threading.Lock()
camera_stop = threading.Event()
stop_event = threading.Event()

shared = {
    "frame_at": 0.0,
    "target_at": 0.0,
    "xy": None,
    "raw": None,
    "measurement": None,
    "error": None
}

robot = None
log = {
    "mode": "HIGH_APPROACH_CAPTURE_ONLY",
    "motion_attempted": False,
    "attempted_batches": 0,
    "sent_batches": 0,
    "stage_readback": {},
    "physical_grasp_verified": False,
    "physical_placement_verified": False
}
run_dir = loop.LOG_ROOT / (
    "high_capture_" + time.strftime("%Y%m%d_%H%M%S")
)
run_dir.mkdir(parents=True, exist_ok=False)
logfile = run_dir / "high_approach.json"

def camera_worker():
    while not camera_stop.is_set():
        try:
            packet = stream.packets.get(timeout=0.1)
        except queue.Empty:
            continue

        captured_at, raw, error = packet

        if raw is None:
            with lock:
                shared["error"] = error
            continue

        measurement = base.measure_frame(raw, model)
        measurement = base.fresh_measurement(
            measurement, captured_at,
            now=time.monotonic(), timeout=0.75
        )

        with lock:
            shared["frame_at"] = captured_at
            shared["raw"] = raw.copy()
            shared["measurement"] = measurement

            if (measurement.status == "target"
                and measurement.robot_xy_mm is not None):
                shared["xy"] = tuple(
                    map(float, measurement.robot_xy_mm)
                )
                shared["target_at"] = time.monotonic()
            else:
                shared["xy"] = None

try:
    print("[相机] 启动")
    stream.start()

    worker = threading.Thread(
        target=camera_worker, daemon=True
    )
    worker.start()

    deadline = time.monotonic() + 30

    while not model.ready:
        if time.monotonic() > deadline:
            raise RuntimeError("30秒内未完成棋盘标定")
        time.sleep(0.05)

    print("[标定] 已就绪")

    port = base.find_ch340_port()
    robot = base.ESP32Link(port)

    first = robot.all_positions()
    current = robot.all_positions()

    if max(abs(first[i] - current[i]) for i in range(6)) > 15:
        raise RuntimeError("PRAD波动超过15us，停止")

    if not loop.is_neutral_pose(current):
        raise RuntimeError(
            f"机械臂不在初始姿态：{current}"
        )

    print("[PRAD]", current)

    target = loop.wait_for_target_reacquire(
        shared, lock, EXPECTED_XY, stop_event,
        stage="右上角历史失败点重新定位",
        timeout=20,
        tolerance=TOLERANCE_MM
    )

    loop.validate_locked_target(
        base, model.corners_robot_mm.copy(), target
    )

    print(
        f"[目标确认] X={target[0]:.2f}, "
        f"Y={target[1]:.2f} mm"
    )

    poses, source = base.load_factory_data()

    high = base.build_high_approach(
        current, target, poses
    )

    for item in high["commands"]:
        item["duration_ms"] = min(
            int(item["duration_ms"]),
            int(pick.MOVE_MS)
        )

    if high["max_adjacent_pwm_delta_us"] > 40:
        raise RuntimeError("高位轨迹单步PWM变化超过40us")

    # 完整抓放轨迹只做规划检查，不执行
    plan = loop.build_cycle_plan(
        base, pick, target[0], target[1],
        high["end_pose_pwm"],
        high_end_pose=high["end_pose_pwm"]
    )

    mismatch = max(
        abs(int(plan["end_high_pose_us"][i])
            - int(high["end_pose_pwm"][i]))
        for i in range(6)
    )

    if mismatch > 15:
        raise RuntimeError(
            f"抓放规划与高位终点差异{mismatch}us"
        )

    print("[高位轨迹批次]", len(high["commands"]))
    print("[高位终点]", high["end_pose_pwm"])
    print("[规划检查] PASS")
    print()
    print("本次只移动到高位，不执行下降和抓取。")

    if input("确认执行高位对准？输入 YES：").strip() != "YES":
        raise RuntimeError("操作者取消")

    log.update({
        "target_xy_mm": list(target),
        "initial_prad": current,
        "factory_source": source,
        "high_approach_plan": {
            "commands": len(high["commands"]),
            "end_pose_pwm": high["end_pose_pwm"],
            "max_adjacent_pwm_delta_us":
                high["max_adjacent_pwm_delta_us"]
        }
    })

    base.write_json(logfile, log)

    loop.execute_high_approach(
        base, robot, log, logfile, high,
        stop_event, shared, lock
    )

    actual = robot.all_positions()
    log["after_high_approach_prad"] = actual
    log["status"] = "HIGH_APPROACH_CAPTURED_NO_DESCENT"

    # 等待运动结束后的新相机画面
    time.sleep(0.6)

    with lock:
        raw = (
            shared["raw"].copy()
            if shared["raw"] is not None else None
        )
        measurement = shared["measurement"]
        live_xy = shared["xy"]

    if raw is None:
        raise RuntimeError("没有取得高位相机照片")

    raw_path = run_dir / "high_approach_raw.png"
    overlay_path = run_dir / "high_approach_overlay.png"

    overlay = raw.copy()

    if measurement is not None:
        if measurement.box_xywh is not None:
            x, y, w, h = measurement.box_xywh
            cv2.rectangle(
                overlay, (x, y), (x+w, y+h),
                (0, 255, 0), 2
            )
        if measurement.uv_px is not None:
            cv2.drawMarker(
                overlay,
                tuple(map(round, measurement.uv_px)),
                (0, 255, 255),
                cv2.MARKER_CROSS, 25, 2
            )

    cv2.imwrite(str(raw_path), raw)
    cv2.imwrite(str(overlay_path), overlay)

    log["capture_raw"] = str(raw_path)
    log["capture_overlay"] = str(overlay_path)
    log["live_target_xy_mm"] = (
        list(live_xy) if live_xy is not None else None
    )
    log["after_high_approach_prad"] = actual

    base.write_json(logfile, log)

    report = (
        f"目标XY: {target}\n"
        f"高位实际PRAD: {actual}\n"
        f"高位照片: {raw_path}\n"
        f"标注照片: {overlay_path}\n"
        f"运行日志: {logfile}\n"
        "状态: 仅高位对准，未下降、未抓取、未复位\n"
    )

    (run_dir / "capture_report.txt").write_text(
        report, encoding="utf-8"
    )
    print("\n" + report)

    try:
        os.startfile(str(overlay_path))
    except Exception:
        pass

except Exception as e:
    log["error"] = repr(e)
    log["status"] = "STOPPED_OR_FAILED"
    try:
        base.write_json(logfile, log)
    except Exception:
        pass

    if robot is not None and log.get("motion_attempted"):
        robot.stop()

    print("[停止]", repr(e))

finally:
    if robot is not None:
        robot.close()

    camera_stop.set()
    stream.stop()
    if "worker" in locals():
        worker.join(timeout=2)
    if hasattr(stream, "thread"):
        stream.thread.join(timeout=1)
