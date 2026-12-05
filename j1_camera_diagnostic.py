import sys, time, math, json, queue, threading
from pathlib import Path
import cv2
import importlib.util

ROOT = Path(__file__).resolve().parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

loop = load("j1_diag_loop", ROOT / "j1_loop_fixed_target.py")
pick, base = loop.load_existing()

expected = (173.5049, -41.1803)
saved = base.PlanarCalibration.from_file()
model = base.LiveBoardCalibration(saved.width, saved.height)
stream = base.CameraStream(0, model.width, model.height, "dshow")

stream.start()
last_frame = 0
last_status = None
stable = []
start = time.monotonic()
deadline = start + 35
last_raw = None

try:
    print("[诊断] 仅相机，不连接机械臂")
    while time.monotonic() < deadline:
        try:
            captured, raw, error = stream.packets.get(timeout=0.1)
        except queue.Empty:
            continue

        if raw is None:
            print("[相机错误]", error)
            continue

        if captured <= last_frame:
            continue
        last_frame = captured
        last_raw = raw.copy()

        result = base.measure_frame(raw, model)
        status = result.status
        xy = result.robot_xy_mm

        if status != last_status:
            print("[视觉状态]", status, getattr(result, "detail", ""))
            last_status = status

        if not model.ready:
            stable.clear()
            continue

        if status == "target" and xy is not None:
            xy = tuple(map(float, xy))
            distance = math.dist(xy, expected)

            if distance <= 5.0:
                if not stable or math.dist(xy, stable[-1]) <= 3.0:
                    stable.append(xy)
                else:
                    stable = [xy]
            else:
                stable.clear()

            print(
                f"[目标] X={xy[0]:.2f}, Y={xy[1]:.2f} "
                f"| 距历史坐标={distance:.2f}mm "
                f"| 稳定帧={len(stable)}/3"
            )
        else:
            stable.clear()

        view = raw.copy()
        if result.box_xywh is not None:
            x,y,w,h = result.box_xywh
            cv2.rectangle(view,(x,y),(x+w,y+h),(0,255,0),2)

        cv2.imshow("J1 CAMERA DIAGNOSTIC - NO ROBOT", view)
        if cv2.waitKey(1) & 0xff == ord("q"):
            break

    if last_raw is not None:
        out = ROOT / "J1_视觉诊断照片.png"
        cv2.imwrite(str(out), last_raw)
        print("[照片]", out)

    print("[棋盘标定]", model.ready)
    print("[诊断结束]")

finally:
    stream.stop()
    stream.thread.join(timeout=2)
    cv2.destroyAllWindows()
