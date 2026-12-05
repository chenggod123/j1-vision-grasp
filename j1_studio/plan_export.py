# -*- coding: utf-8 -*-
"""J1 Studio planner adapter.

The Studio process calls this adapter with the live target and the current six
PRAD values. It returns the exact high-approach and pick/place PWM plan that the
controller will execute after the Studio playback gate passes.
"""
from pathlib import Path
import sys
import json
import math
import argparse
import importlib.util


def _load_loop(root):
    root = Path(root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    studio_dir = root / "j1_studio"
    if str(studio_dir) not in sys.path:
        sys.path.insert(0, str(studio_dir))
    src = root / "j1_loop_fixed_target.py"
    spec = importlib.util.spec_from_file_location("j1_studio_loop", src)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载J1循环规划模块：{src}")
    loop = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loop
    spec.loader.exec_module(loop)
    return loop


def export(root, x, y, home=None):
    loop = _load_loop(root)
    pick, base = loop.load_existing()

    if home is None:
        home = {i: 1500 for i in range(6)}
    else:
        if isinstance(home, dict):
            home = {i: int(home.get(i, home.get(str(i)))) for i in range(6)}
        else:
            home = {i: int(home[i]) for i in range(6)}
    if set(home) != set(range(6)):
        raise ValueError("仿真初始PRAD必须包含000～005六路")

    x, y = float(x), float(y)
    poses, source = base.load_factory_data()
    high = base.build_high_approach(home, (x, y), poses)
    for item in high["commands"]:
        item["duration_ms"] = min(
            int(item["duration_ms"]), int(pick.MOVE_MS)
        )

    plan = loop.build_cycle_plan(
        base, pick, x, y, high["end_pose_pwm"],
        high_end_pose=high["end_pose_pwm"]
    )
    mismatch = max(
        abs(int(plan["end_high_pose_us"][i]) - int(high["end_pose_pwm"][i]))
        for i in range(6)
    )
    if mismatch > loop.READBACK_START_TOL_US:
        raise RuntimeError(f"抓放结束高位与初始进入轨迹终点不一致：{mismatch}us")
    loop.add_return_home_to_plan(plan, high, fast_duration_ms=pick.MOVE_MS)

    frames = []
    t = 0

    def frame(pose, stage, ms):
        nonlocal t
        ms = int(ms)
        t += ms
        fk = base._cad_model_fk(pose)
        tip_z = pick.nominal_tip_z(base, pose)
        return {
            "stage": str(stage),
            "t_ms": t,
            "dt_ms": ms,
            "pwm": [int(pose[i]) for i in range(6)],
            "tcp": [float(fk[0]), float(fk[1]), float(fk[2])],
            "pitch": float(fk[3]),
            "tip_z": float(tip_z),
        }

    frames.append(frame(home, "HOME", 0))
    for item in high["commands"]:
        frames.append(frame(item["pose"], item["phase"], item["duration_ms"]))
    for stage, items in plan["segments"].items():
        for item in items:
            frames.append(frame(item["pose"], stage, item["duration_ms"]))

    if len(frames) < 2:
        raise ValueError("仿真没有生成完整运动轨迹")

    pwm_rows = [item["pwm"] for item in frames]
    max_step = max(
        (max(abs(a[i] - b[i]) for i in range(6))
         for a, b in zip(pwm_rows, pwm_rows[1:])),
        default=0
    )
    min_tip = min(float(item["tip_z"]) for item in frames)
    high_min_tip = min(
        [float(frame_item["tip_z"]) for frame_item in frames
         if frame_item["stage"] in ("FACTORY_G3", "FACTORY_G4", "HIGH_APPROACH")]
        or [float("inf")]
    )
    all_pwm_valid = all(
        650 <= value <= 2350
        for row in pwm_rows for value in row
    )
    all_finite = all(
        math.isfinite(value)
        for item in frames
        for value in (item["t_ms"], item["pitch"], item["tip_z"], *item["tcp"])
    )
    durations_valid = all(int(item["dt_ms"]) > 0 for item in frames[1:])
    home_return = pwm_rows[-1] == [int(home[i]) for i in range(6)]
    step_limit = max_step <= max(
        int(base.APPROACH_PWM_STEP_LIMIT_US), int(pick.MAX_STEP_PWM)
    )
    tip_clearance = min_tip >= float(pick.MIN_ESTIMATED_TIP_Z)
    high_clearance = high_min_tip >= float(base.APPROACH_TIP_MIN_Z_MM)

    checks = {
        "ik_and_existing_pose_guards": True,
        "all_pwm_within_650_2350": bool(all_pwm_valid),
        "max_adjacent_pwm_step_le_40": bool(step_limit),
        "estimated_finger_tip_clearance": bool(tip_clearance),
        "high_approach_tip_clearance": bool(high_clearance),
        "finite_trajectory_values": bool(all_finite),
        "positive_motion_durations": bool(durations_valid),
        "return_to_exact_initial_prad": bool(home_return),
        "complete_trajectory": bool(len(frames) > 1 and bool(plan["segments"])),
    }
    checks["pass"] = all(checks.values())

    return {
        "frames": frames,
        "pick": [x, y],
        "drop": [float(plan["xy_drop_nominal_mm"][0]),
                 float(plan["xy_drop_nominal_mm"][1])],
        "source": source,
        "geometry": [float(base.L0), float(base.L1),
                    float(base.L2), float(base.L3)],
        "min_tip": float(min_tip),
        "high_min_tip": float(high_min_tip),
        "max_step": int(max_step),
        "checks": checks,
        "collision_check": "NOT_IMPLEMENTED",
        "simulation_scope": (
            "运动学轨迹预演与软件约束检查；未实现全臂碰撞检测，"
            "不证明真实TCP、夹取成功或放置成功"
        ),
        "high_plan": high,
        "plan": plan,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--x", type=float)
    parser.add_argument("--y", type=float)
    parser.add_argument("--home-json", type=Path)
    parser.add_argument("--request", type=Path)
    args = parser.parse_args()

    try:
        request_id = None
        if args.request:
            request = json.loads(args.request.read_text(encoding="utf-8"))
            request_id = request.get("request_id")
            xy = request["target_xy_mm"]
            home = request["initial_prad_us"]
            if not isinstance(xy, list) or len(xy) != 2:
                raise ValueError("仿真请求缺少目标XY")
            data = export(args.root, xy[0], xy[1], home=home)
            data["request_id"] = request_id
            data["schema"] = 1
        else:
            if args.x is None or args.y is None:
                parser.error("离线模式必须提供--x和--y")
            home = None
            if args.home_json:
                home = json.loads(args.home_json.read_text(encoding="utf-8"))
            data = export(args.root, args.x, args.y, home=home)
        print(json.dumps(data, ensure_ascii=True, allow_nan=False))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
