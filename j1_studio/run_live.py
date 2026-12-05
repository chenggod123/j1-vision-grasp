"""R6.0 launcher. Studio gates and supplies the exact plan; controller executes it."""
import argparse
import importlib.util
from pathlib import Path
import sys
import time
from live_bridge import Publisher

RETRY_DELAYS = (0.02, 0.04, 0.08, 0.12, 0.20, 0.25)


def write_with_retry(original, base, path, log, *, sleep=time.sleep):
    """Retry only transient permission/sharing errors. Never skip a required log.
    Motion remains blocked until the original writer has actually succeeded.
    """
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return original(base, path, log)
        except OSError as exc:
            winerror = getattr(exc, 'winerror', None)
            retryable = winerror in (5, 32, 33) or (winerror is None and isinstance(exc, PermissionError))
            if not retryable or attempt == len(RETRY_DELAYS):
                raise
            if attempt == 0:
                print('[日志] 文件短暂占用，正在重试；未跳过原安全检查。', flush=True)
            sleep(RETRY_DELAYS[attempt])


def install_hooks(loop, pub, pitch=None):
    original_write = loop.write_log
    original_load = loop.load_existing
    last_task = None

    def load():
        pick, base = original_load()
        if pitch is not None:
            base.TOOL_PITCH_DEG = float(pitch)
        print(f'[R6.0] 当前工具俯仰角 {base.TOOL_PITCH_DEG:.1f} deg；原关节保护仍启用。', flush=True)
        return pick, base

    def observed_write(base, path, log):
        nonlocal last_task
        write_with_retry(original_write, base, path, log)
        if pub is None:
            return
        try:
            pub.observe(path, log)
            if pub.target_source == 'LOCKED' and pub.target is not None:
                key = (str(path), tuple(pub.target), pub.plan is not None)
                if key != last_task:
                    print(f'[遥测发布] cycle={pub.cycle} XY={pub.target} plan={pub.plan is not None}', flush=True)
                    last_task = key
        except Exception:
            pass  # display failures cannot change motion decisions
    loop.load_existing = load
    loop.write_log = observed_write


def main():
    # An explicit test override; preserve the original -64 default.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--pitch', type=float, choices=[-64.0, -62.0], default=None)
    options, original_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *original_args]
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    path = root / 'j1_loop_fixed_target.py'
    spec = importlib.util.spec_from_file_location('j1_original_live', path)
    loop = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loop
    spec.loader.exec_module(loop)
    pub = None
    # Only physical --execute mode publishes live telemetry; simulation-only never opens a socket.
    if ('--execute' in original_args and '--dry-run' not in original_args
            and '--simulate-only' not in original_args):
        try:
            pub = Publisher()
        except OSError as exc:
            print('[遥测不可用] 原控制器仍可独立运行：', exc, flush=True)
    install_hooks(loop, pub, options.pitch)
    if '--simulate-only' in original_args:
        print('[R6.1] 纯仿真模式：相机坐标→Studio计算IK/PWM→播放完整轨迹→PASS/FAIL。', flush=True)
        print('[R6.1] 不连接COM3、不读取PRAD、不发送任何舵机指令。', flush=True)
    else:
        print('[R6.0] Studio计算IK/PWM并播放完整轨迹；控制器等待仿真PASS后执行同一份计划。', flush=True)
        print('[R6.0] UDP仍只读显示已发送指令/PRAD；仿真门禁失败或超时将阻止运动。', flush=True)
    try:
        if pub is not None:
            pub.emit('state')
        return loop.main()
    finally:
        if pub is not None:
            try:
                pub.finish()
            except Exception:
                pass


if __name__ == '__main__':
    raise SystemExit(main())
