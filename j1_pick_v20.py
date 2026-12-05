# -*- coding: utf-8 -*-
"""J1 快速抓取→底座顺时针90°→放置；由循环主程序调度。

复用：J1_标准相机_实机高位对准_修复串口导入.py 内的 ESP32Link、CAD IK 和坐标定义。
本文件没有重写/修改相机、标定和原有机械臂控制程序。

使用：
  python J1_实机抓取旋转放置_分段确认.py --dry-run
  python J1_实机抓取旋转放置_分段确认.py --execute --x 169.22 --y 0.95

前提：刚完成高位对准、夹爪处在红块正上方，红块和棋盘均未移动。
本模块提供抓放轨迹，由 j1_loop_v20.py 统一执行连续循环。
异常停止：Ctrl+C 或切断独立舵机动力电源，软件停止不能取代物理急停。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

BASE_SCRIPT = Path(__file__).with_name('j1_camera_v20.py')
OUTDIR = Path(__file__).parent / 'J1_实机分段记录'
APPROACH_Z = 90.0   # 上一次真实对准已验证到达的名义 TCP 高度
PLACE_Z = 55.0     # 名义放置松爪高度
GRASP_Z = 40.0      # 仅 CAD 名义接触假设；首次必须现场确认
OPEN_PWM = 1200     # 原厂 G0004 张爪
CLOSE_PWM = 1700    # 原厂 G0006 闭爪
MIN_ESTIMATED_TIP_Z = 10.0
MAX_STEP_PWM = 40
MOVE_MS = 120
GRIP_MOVE_MS = 280
ANGLE_STEP_PWM = 40
READBACK_TOL = 75


def read_existing():
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(f'找不到依赖的已成功实机程序：{BASE_SCRIPT}')
    # 显式导入已有脚本，避免复制相机、串口或运动学逻辑。
    spec = importlib.util.spec_from_file_location('j1_approved_approach', BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError('无法加载原有实机脚本')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ('solve_pose', '_cad_model_fk', 'rotate_clockwise_vision_xy',
                 'ESP32Link', 'find_ch340_port'):
        if not hasattr(module, name):
            raise RuntimeError(f'原有程序缺少接口：{name}')
    return module


def nominal_tip_z(base, pose):
    xx, yy, z, pitch = base._cad_model_fk(pose)
    return z + (base.FINGER_TIP_MM - base.CAD_TCP_DISTANCE_MM) * math.sin(math.radians(pitch))


def guard_pose(base, pose, stage):
    if set(pose) != set(range(6)) or not all(type(pose[i]) is int and 650 <= pose[i] <= 2350 for i in range(6)):
        raise ValueError(f'{stage} PWM 越界：{pose}')
    tip = nominal_tip_z(base, pose)
    if not math.isfinite(tip) or tip < MIN_ESTIMATED_TIP_Z:
        raise ValueError(f'{stage} 名义指尖高度不足：{tip:.2f}mm')
    return tip


def append_interpolation(base, seq, cur, target, stage, *, per_step=MAX_STEP_PWM, duration=MOVE_MS):
    """对全6路PWM分段插值，最后一段到达精确目标。"""
    start = dict(cur)
    if set(target) != set(range(6)):
        raise ValueError(f'{stage} 目标缺少舵机')
    n = max(1, math.ceil(max(abs(target[i] - start[i]) for i in range(6)) / per_step))
    for k in range(1, n + 1):
        pose = {i: int(round(start[i] + (target[i] - start[i]) * k / n)) for i in range(6)}
        guard_pose(base, pose, stage)
        delta = max(abs(pose[i] - cur[i]) for i in range(6))
        if delta > per_step:
            raise ValueError(f'{stage} 单步PWM变化{delta}us 超限')
        seq.append({'stage': stage, 'pose': pose, 'duration_ms': duration, 'tip_z_estimate_mm': round(nominal_tip_z(base, pose), 2)})
        cur = pose
    return cur


def build_plan(base, x, y, current):
    """从已到达的高位 Z90 开始规划，不会重新执行 G3/G4，也不擅自复位。"""
    if not (145 <= x <= 250 and abs(y) <= 60):
        raise ValueError('红块坐标超出旧工程允许的前方工作区；拒绝')
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError('目标坐标非法')
    # 与上次成功的实机高位对准解比较；防止不知从何处开始。
    expected_high = base.solve_pose(x, y, APPROACH_Z)['pwm_us']
    if any(abs(current[i] - expected_high[i]) > 45 for i in range(4)):
        raise ValueError(f'当前机械臂不在相应高位对准姿态。实测000～003={[current[i] for i in range(4)]}，理论={expected_high}')
    if abs(current[5] - OPEN_PWM) > 55:
        raise ValueError(f'夹爪当前未处于已知张开位置：005={current[5]}us，期望约{OPEN_PWM}us')
    guard_pose(base, current, 'START')
    start = dict(current)
    cur = dict(current)
    segments = {}

    def segment(name):
        segments[name] = []
        return segments[name]

    # 1) 下降：分三次人工确认。高位对准 ≠ 夹爪侧向完全对准，不能一次盲降50mm。
    # Z70时名义指尖44mm，仍高于方块30mm顶面；Z55时指尖约29mm，开始进入方块高度。
    for stage, heights in (
        ('DESCEND_TO_70', (85, 80, 75, 70)),
        ('DESCEND_TO_55', (65, 60, 55)),
        ('DESCEND_TO_40', (50, 45, 40)),
    ):
        seq = segment(stage)
        for z in heights:
            v = base.solve_pose(x, y, float(z))['pwm_us']
            target = {**cur, **{i: int(v[i]) for i in range(4)}}
            cur = append_interpolation(base, seq, cur, target, stage)
    # 2) 闭爪，不移动其他关节
    seq = segment('GRIP_CLOSE')
    cur = append_interpolation(base, seq, cur, {**cur, 5: CLOSE_PWM}, 'GRIP_CLOSE', duration=GRIP_MOVE_MS)
    # 3) 抬起（夹爪保持闭合）
    seq = segment('LIFT')
    for z in range(45, 91, 5):
        v = base.solve_pose(x, y, float(z))['pwm_us']
        target = {**cur, **{i: int(v[i]) for i in range(4)}}
        cur = append_interpolation(base, seq, cur, target, 'LIFT')

    # 4) 顺时针90°：只改变000底座PWM，其他关节全部保持高位
    # 顺时针方向按V1.6已验证的逆时针映射取反；000号底座PWM应下降。
    seq = segment('ROTATE_CW90')
    rotated_x, rotated_y = base.rotate_clockwise_vision_xy(x, y, 90.0)
    rotated_solve = base.solve_pose(rotated_x, rotated_y, APPROACH_Z)['pwm_us']
    goal0 = int(rotated_solve[0])
    if not (600 <= current[0] - goal0 <= 740):
        raise ValueError(f'顺时针90°目标底座脉宽方向异常：起点{current[0]}, 终点{goal0}')
    cur = append_interpolation(base, seq, cur, {**cur, 0: goal0}, 'ROTATE_CW90', per_step=ANGLE_STEP_PWM)

    # 5) 顺时针旋转后的放置点下降至Z55，不再下降至Z40。
    for stage, heights in (
        ('PLACE_TO_70', (85, 80, 75, 70)),
        ('PLACE_TO_55', (65, 60, 55)),
    ):
        seq = segment(stage)
        for z in heights:
            v = base.solve_pose(rotated_x, rotated_y, float(z))['pwm_us']
            target = {**cur, **{i: int(v[i]) for i in range(4)}}
            cur = append_interpolation(base, seq, cur, target, stage)
    # 6) 松爪
    seq = segment('GRIP_OPEN')
    cur = append_interpolation(base, seq, cur, {**cur, 5: OPEN_PWM}, 'GRIP_OPEN', duration=GRIP_MOVE_MS)
    # 7) 从放置点抬起
    seq = segment('RETREAT')
    for z in range(int(PLACE_Z) + 5, int(APPROACH_Z) + 1, 5):
        v = base.solve_pose(rotated_x, rotated_y, float(z))['pwm_us']
        target = {**cur, **{i: int(v[i]) for i in range(4)}}
        cur = append_interpolation(base, seq, cur, target, 'RETREAT')
    # 8) 回到正前方高位待命（不声称为原厂机械零位）
    seq = segment('RETURN_HIGH')
    cur = append_interpolation(base, seq, cur, {**cur, 0: start[0]}, 'RETURN_HIGH', per_step=ANGLE_STEP_PWM)
    return {'xy_pick_mm': [x, y], 'xy_drop_nominal_mm': [round(rotated_x, 2), round(rotated_y, 2)],
            'start_prad_us': start, 'end_high_pose_us': cur, 'segments': segments,
            'note': '不证明真实TCP、转向、落料区、碰撞安全及夹取成功；只允许本次人工分段确认。'}


def stage_summary(segments):
    return ', '.join(f'{key}={len(val)}段' for key, val in segments.items())


def write_log(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def require_confirmation(name, description, *, execute):
    print("\n" + "=" * 55)
    print(f"[确认] {name}: {description}")
    print("请观察机器人姿态、周围障碍和电源急停。")
    print("输入 YES 继续，NO 取消；大小写不限。")

    if not execute:
        return

    while True:
        answer = input(
            f"确认执行 {name}？[YES/NO]："
        ).strip().upper()

        if answer == "YES":
            print(f"[确认通过] {name}")
            return

        if answer == "NO":
            raise InterruptedError(
                f"人工取消阶段 {name}，禁止后续动作"
            )

        print("[输入无效] 请重新输入 YES 或 NO，不会自动执行。")


def execute_stage(base, robot, log, path, key, segment):
    # 闭爪后，以下阶段不再发送005运动指令。
    grip_hold_stages = {
        'LIFT', 'ROTATE_CW90',
        'PLACE_TO_70', 'PLACE_TO_55'
    }
    open_hold_stages = {'RETREAT', 'RETURN_HIGH'}
    skip_gripper = grip_hold_stages | open_hold_stages

    print(f'\n[阶段开始] {key}，{len(segment)}个细分动作', flush=True)

    for idx, command in enumerate(segment, 1):
        pose = dict(command['pose'])

        # 夹持期间不重复发送005，保留最后一次闭爪命令。
        if key in skip_gripper:
            pose.pop(5, None)

        # 先记录发送尝试，防止串口部分发送后异常而漏掉停止尝试。
        log['motion_attempted'] = True
        log['attempted_batches'] = log.get('attempted_batches', 0) + 1
        log['last_attempted_stage'] = key
        log['last_attempted_step'] = idx
        log['last_attempted_pose_us'] = pose
        log['last_attempted_servo_ids'] = sorted(pose)
        write_log(path, log)

        robot.move(pose, command['duration_ms'])

        # 只有通信函数正常返回，才计入完成批次。
        log['sent_batches'] = log.get('sent_batches', 0) + 1
        log['last_completed_stage'] = key
        log['last_completed_step'] = idx
        write_log(path, log)

        deadline = time.monotonic() + command['duration_ms'] / 1000 + 0.04
        while time.monotonic() < deadline:
            time.sleep(0.02)

        if idx == len(segment) or idx % 10 == 0:
            print(f'  {idx}/{len(segment)}', flush=True)

    # 阶段结束后读取六路PRAD。
    actual = robot.all_positions()
    planned = segment[-1]['pose']

    all_delta = max(
        abs(actual[i] - planned[i]) for i in range(6)
    )

    gripper_delta = abs(actual[5] - planned[5])
    reference = None

    if key == 'GRIP_CLOSE':
        # 记录闭爪后的实际回读，等待下一阶段人工验收。
        log['grip_hold_prad_us'] = actual[5]

        # 005接触物体后的偏差不作为普通位置跟随误差。
        checked_delta = max(
            abs(actual[i] - planned[i]) for i in range(5)
        )

    elif key in grip_hold_stages:
        reference = log.get('grip_hold_prad_us')
        if reference is None:
            raise RuntimeError('缺少闭爪回读基准，禁止抬升')

        gripper_delta = abs(actual[5] - reference)
        checked_delta = max(
            max(abs(actual[i] - planned[i]) for i in range(5)),
            gripper_delta
        )

    elif key == 'GRIP_OPEN':
        log['grip_open_prad_us'] = actual[5]
        checked_delta = all_delta

    elif key in open_hold_stages:
        reference = log.get('grip_open_prad_us')
        if reference is None:
            raise RuntimeError('缺少张爪回读基准，禁止继续')

        gripper_delta = abs(actual[5] - reference)
        checked_delta = max(
            max(abs(actual[i] - planned[i]) for i in range(5)),
            gripper_delta
        )

    else:
        checked_delta = all_delta

    log.setdefault('stage_readback', {})[key] = {
        'PRAD': actual,
        'expected': planned,
        'max_delta_us': all_delta,
        'checked_max_delta_us': checked_delta,
        'gripper_delta_us': gripper_delta,
        'gripper_reference_us': reference
    }

    write_log(path, log)

    print(
        f'[阶段回读] {key} 全通道偏差={all_delta}us，'
        f'保护检查偏差={checked_delta}us，'
        f'005回读={actual[5]}us',
        flush=True
    )

    if checked_delta > READBACK_TOL:
        raise RuntimeError(
            f'{key} 受检位置回读偏差过大：{checked_delta}us'
        )


def run(args):
    base = read_existing()
    # 所有离线计算用上一次已成功的高位PWM作为样例；它不是当前实测值。
    example = {0: 1502, 1: 1332, 2: 1846, 3: 873, 4: 1494, 5: 1200}
    if args.dry_run:
        plan = build_plan(base, args.x, args.y, example)
        print('[DRY-RUN] 不打开COM3，不发送任何运动指令')
        print('抓取点:', plan['xy_pick_mm'], '理论放置点:', plan['xy_drop_nominal_mm'])
        print('全段:', stage_summary(plan['segments']))
        print('最大PWM:', max(p['pose'][i] for s in plan['segments'].values() for p in s for i in range(6)))
        print('最小名义指尖Z:', min(p['tip_z_estimate_mm'] for s in plan['segments'].values() for p in s))
        print('注意：此为离线模拟；机械臂和方块真实位置未检查。')
        return
    if not args.execute:
        raise ValueError('必须明确加 --execute 才会启用真实机械臂')
    require_confirmation('启动前',
                         f'确认红块仍在上次高位对准的 X={args.x:.2f},Y={args.y:.2f} mm；'
                         '机械臂仍悬停在红块上方，周边没有人、线材、障碍；', execute=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime('grasp_rotate_%Y%m%d_%H%M%S_%f.json')
    logfile = OUTDIR / name
    log = {'mode': 'ONE_SHOT_HUMAN_GATED', 'x_mm': args.x, 'y_mm': args.y,
           'status': 'CONNECTING', 'sent_batches': 0, 'stage_readback': {},
           'physical_grasp_verified': False, 'cw_and_drop_verified': False}
    write_log(logfile, log)
    robot = None
    try:
        port = base.find_ch340_port()
        print(f'[连接] 发现{port}，读取当前6路PRAD...', flush=True)
        robot = base.ESP32Link(port)
        a, b = robot.all_positions(), robot.all_positions()
        if max(abs(a[i] - b[i]) for i in range(6)) > 15:
            raise RuntimeError('两次PRAD波动>15us，拒绝运动')
        plan = build_plan(base, args.x, args.y, b)
        log['initial_prad'] = b
        log['plan'] = plan
        log['status'] = 'READY_HUMAN_GATES'
        write_log(logfile, log)
        print(f'[预检通过] 当前PWM={b}; 计划{stage_summary(plan["segments"])}', flush=True)
        print(f'[放置点] 理论 (X={plan["xy_drop_nominal_mm"][0]},Y={plan["xy_drop_nominal_mm"][1]})mm', flush=True)
        desc = {
            'DESCEND_TO_70': '首次下降至名义TCP Z70mm：预计夹爪指尖约44mm，仍高于方块顶面30mm',
            'DESCEND_TO_55': '确认两根夹指确实分别在红块两侧，且与方块侧面有间隙；下降到指尖约29mm',
            'DESCEND_TO_40': '确认前段没有擦碰，仍能沿方块两侧安全下降；名义指尖约14mm，继续到抓取位',
            'GRIP_CLOSE': '确认夹爪两侧有足够间隙、可抓30mm方块；005号闭爪',
            'LIFT': '确认夹爪已经夹紧且方块未卡住桌面，向上抬起至Z=90mm',
            'ROTATE_CW90': '确认底座顺时针90°整段旋转扫掠范围无障碍，夹持保持',
            'PLACE_TO_70': '确认顺时针旋转后的理论放置点是同一高度桌面、桌面平整无遮挡，下降到Z70mm',
            'PLACE_TO_55': '确认夹住的方块没有脱落且下降路线安全，继续到Z55mm',
            'GRIP_OPEN': '确认Z55处方块可安全释放，005号张爪',
            'RETREAT': '确认松爪已完成，从放置点上升脱离物体',
            'RETURN_HIGH': '确认上方通道无障碍，底座旋回正前方的高位待命姿态（非原厂全关节回零）',
        }
        for key, segment in plan['segments'].items():
            require_confirmation(key, desc[key], execute=True)

            # 只有人工确认夹持成功后，才记录人工验收状态。
            if key == 'LIFT':
                log['physical_grasp_verified'] = True
                log['grasp_verification_method'] = 'HUMAN_CONFIRMED'
                write_log(logfile, log)

            execute_stage(base, robot, log, logfile, key, segment)
        log['status'] = 'COMMANDS_SENT_NOT_PHYSICALLY_VERIFIED'
        log['last_readback'] = robot.all_positions()
        write_log(logfile, log)
        print('\n[完成] 本次一次性抓取/旋转/放置指令已结束；结果需要现场目视确认。')
        print('[日志]', logfile)
        print('注意：不会自动重复下一轮，不等于抓取和复位已经实机验收。')
    except BaseException as exc:
        log['status'] = 'STOPPED_OR_FAILED'
        log['stop_reason'] = repr(exc)
        write_log(logfile, log)
        print(f'\n[停止] {exc}\n[日志] {logfile}', flush=True)
        if robot is not None and log.get('motion_attempted', False):
            robot.stop()
        # 不自动回零：未知当前位置时复位可能造成碰撞。
        return
    finally:
        if robot is not None:
            robot.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true', help='只离线检查整段运动规划，不接COM3')
    p.add_argument('--execute', action='store_true', help='在各阶段YES确认后，真实执行一轮')
    p.add_argument('--x', type=float, default=169.22, help='上一轮标准相机识别的方块底座X，单位mm')
    p.add_argument('--y', type=float, default=0.95, help='上一轮标准相机识别的方块底座Y，单位mm')
    args = p.parse_args()
    if args.dry_run and args.execute:
        p.error('--dry-run 与 --execute 只能选一个')
    run(args)

if __name__ == '__main__':
    main()
