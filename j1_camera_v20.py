"""棋盘格实时平面标定与红块坐标验证，叠加J1抓放轨迹离线预演。
界面、图像处理、相机及棋盘坐标映射均沿用用户给出的 stable 标准程序。
需同目录存在 pixel_to_robot.py、red_cube_detector.py、原标定JSON/矩阵文件。
安全：默认不发送动作；仅 --execute-approach 且人工确认后允许一次高位移动。
可用 --probe-link 只读检查串口；--self-test 完全离线检查。
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import queue
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from pixel_to_robot import PlanarCalibration
from red_cube_detector import detect_red
import re
import zipfile

# 该串口类来自先前 J1_visual_pick_once.py 的已核对版本。
# 独立内嵌，避免用户电脑上的同名文件版本不同造成 ImportError。
BAUD = 115200
SERVO_BIAS = {0: 0, 1: 10, 2: 10, 3: 10, 4: 10, 5: 10}
FACTORY_FALLBACK = {
    3: {0: 1500, 1: 1500, 2: 1980, 3: 850, 4: 1500, 5: 1500},
    4: {0: 1500, 1: 1500, 2: 1980, 3: 850, 4: 1500, 5: 1200},
    5: {0: 1500, 1: 1300, 2: 1950, 3: 1000, 4: 1500, 5: 1200},
    6: {0: 1500, 1: 1300, 2: 1950, 3: 1000, 4: 1500, 5: 1700},
}

def load_factory_data():
    """读取同目录/下载目录的原厂ZIP；否则使用已核对的原厂动作备份。"""
    roots = [Path(__file__).resolve().parent, Path.home() / "Downloads", Path.home() / "Desktop"]
    archive = None
    for root in roots:
        for name in ("factory(3).zip", "factory.zip"):
            candidate = root / name
            if candidate.is_file():
                archive = candidate
                break
        if archive:
            break

    if archive is None:
        return {g: p.copy() for g, p in FACTORY_FALLBACK.items()}, "内置原厂动作备份"

    with zipfile.ZipFile(archive) as zf:
        action_name = next((n for n in zf.namelist()
                            if n.replace("\\", "/").lower().endswith("/action.txt")
                            or n.lower() == "action.txt"), None)
        global_name = next((n for n in zf.namelist()
                            if n.replace("\\", "/").lower().endswith("/global.txt")
                            or n.lower() == "global.txt"), None)
        if not action_name or not global_name:
            raise RuntimeError("factory.zip 缺少 action.txt 或 global.txt")
        action_text = zf.read(action_name).decode("utf-8-sig")
        global_text = zf.read(global_name).decode("utf-8-sig")

    poses = {}
    for match in re.finditer(r"\{G(000[3-6])(.*?)\}", action_text, re.DOTALL):
        gid = int(match.group(1))
        pairs = re.findall(r"#(\d{3})P(\d{4})T(\d{4})!", match.group(2))
        pose = {int(sid): int(pulse) for sid, pulse, _ in pairs if int(sid) < 6}
        if set(pose) == set(range(6)):
            poses[gid] = pose
    if set(poses) != {3, 4, 5, 6}:
        raise RuntimeError("原厂 G0003-G0006 动作组不完整")

    bias = SERVO_BIAS.copy()
    for sid in range(6):
        found = re.search(rf"^bias{sid}=(-?\d+)\s*$", global_text, re.MULTILINE)
        if found:
            bias[sid] = int(found.group(1))
    if bias != SERVO_BIAS:
        raise RuntimeError(f"factory/global.txt 偏差与本次已核对值不一致：{bias}")

    if poses != FACTORY_FALLBACK:
        raise RuntimeError("ZIP内原厂G0003-G0006与已核对动作不一致；拒绝使用")
    return poses, str(archive)


class ESP32Link:
    def __init__(self, port):
        import serial
        self.ser = serial.Serial(
            port=None, baudrate=BAUD, timeout=0.15, write_timeout=2,
            rtscts=False, dsrdtr=False
        )
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.port = port
        self.ser.open()
        try:
            time.sleep(1.2)
            ready = False
            for _ in range(3):
                self.ser.write(b"\x02\x03\x03\r\n")
                self.ser.flush()
                time.sleep(0.4)
                self.ser.reset_input_buffer()
                self.ser.write(b"print('J1_PICK_READY')\r\n")
                self.ser.flush()
                try:
                    self.wait_marker(b"J1_PICK_READY", 2.5)
                    ready = True
                    break
                except TimeoutError:
                    pass
            if not ready:
                raise RuntimeError("ESP32 MicroPython REPL没有响应")
            self.exec("from machine import UART;import time;u=UART(2,baudrate=115200,tx=17,rx=16,timeout=100)")
        except Exception:
            self.close()
            raise

    def wait_marker(self, marker, timeout=4.0):
        data = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if chunk:
                data.extend(chunk)
                lines = bytes(data).replace(b"\r", b"\n").split(b"\n")
                if any(line.strip() == marker for line in lines):
                    return bytes(data).decode("utf-8", "replace")
        raise TimeoutError("ESP32响应超时：" + repr(bytes(data[-200:])))

    def exec(self, command, timeout=4.0):
        if "\n" in command or "\r" in command:
            raise ValueError("REPL命令必须为单行")
        self.ser.reset_input_buffer()
        self.ser.write((command + ";print('J1_PICK_DONE')\r\n").encode("ascii"))
        self.ser.flush()
        output = self.wait_marker(b"J1_PICK_DONE", timeout)
        if "Traceback" in output or "SyntaxError:" in output:
            raise RuntimeError("ESP32 REPL错误：" + output[-500:])
        return output

    def query(self, sid):
        packet = f"#{sid:03d}PRAD!"
        out = self.exec(
            "u.read();u.write(b'" + packet + "');"
            "time.sleep_ms(350);print('POS',repr(u.read()))"
        )
        found = re.search(r"POS\s+b['\"]#(\d{3})P(\d{3,4})!['\"]", out)
        if not found or int(found.group(1)) != sid:
            raise RuntimeError(f"舵机{sid:03d}位置回读失败：{out[-240:]}")
        value = int(found.group(2))
        if not 500 <= value <= 2500:
            raise RuntimeError(f"舵机{sid:03d}回读值越界：{value}")
        return value

    def all_positions(self):
        """
        优先一次请求六路PRAD，等待与原单路查询相同的350ms。
        若固件没有完整返回六路数据，自动退回原逐路查询，不跳过回读。
        """
        commands = ["u.read()"]
        for sid in range(6):
            commands.append(f"u.write(b'#{sid:03d}PRAD!')")
            commands.append("time.sleep_ms(12)")
        commands.extend([
            "time.sleep_ms(350)",
            "print('POS',repr(u.read()))"
        ])
        try:
            output = self.exec(";".join(commands), timeout=5.0)
            found = {
                int(sid): int(value)
                for sid, value in re.findall(r"#(\d{3})P(\d{3,4})!", output)
                if 0 <= int(sid) <= 5
            }
            if set(found) == set(range(6)) and all(500 <= found[i] <= 2500 for i in range(6)):
                return found
            print("[PRAD批量回读不完整，回退逐路读取]", sorted(found), flush=True)
        except Exception as exc:
            print("[PRAD批量回读异常，回退逐路读取]", repr(exc), flush=True)
        return {sid: self.query(sid) for sid in range(6)}

    def move(self, pose, duration_ms):
        if not 20 <= duration_ms <= 9999:
            raise ValueError("动作时间超出固件范围")
        commands = []
        for sid in sorted(pose):
            pulse = int(pose[sid])
            if not 500 <= pulse <= 2500:
                raise RuntimeError(f"舵机{sid:03d}命令脉宽{pulse}us越界")
            packet = f"#{sid:03d}P{pulse:04d}T{duration_ms:04d}!"
            commands.append(f"u.write(b'{packet}')")
            commands.append("time.sleep_ms(12)")
        self.exec(";".join(commands), timeout=5.0)

    def stop(self):
        try:
            self.exec("u.write(b'#255PDST!')", timeout=2.0)
        except Exception as exc:
            print("[STOP] 软件停止未确认：", exc)

    def close(self):
        try:
            if getattr(self, "ser", None) and self.ser.is_open:
                self.ser.close()
        except Exception:
            pass


def find_ch340_port():
    from serial.tools import list_ports
    matches = []
    for item in list_ports.comports():
        description = (item.description + " " + item.hwid).upper()
        if any(key in description for key in ("CH340", "CH341", "USB-SERIAL", "USB SERIAL")):
            matches.append(item.device)
    if len(matches) != 1:
        raise RuntimeError(f"需要唯一CH340串口，当前检测到：{matches}")
    return matches[0]


ROOT = Path(__file__).resolve().parent
SHANGHAI = timezone(timedelta(hours=8))
WINDOW_TITLE = "J1 标准相机｜实机第一步高位对准（一次性）"

# 当前实验参数：棋盘中心相对底座 X=160 mm、Y=0 mm；
# 7列×10行内角点，格长15 mm。列方向为+X（画面向右），
# 行方向为+Y向画面下方。相机、底座或棋盘移动后，必须重新实测锚点。
BOARD_PATTERN = (7, 10)
BOARD_SQUARE_MM = 15.0
BOARD_CENTER_BASE_MM = (160.0, 0.0)


@dataclasses.dataclass
class LiveBoardCalibration:
    """用当前画面中的棋盘格建立临时单应映射，不改写正式标定文件。"""
    width: int
    height: int
    homography: np.ndarray | None = None
    hull: np.ndarray | None = None
    corners_px: np.ndarray | None = None
    corners_robot_mm: np.ndarray | None = None
    rms_mm: float | None = None
    candidate_points: list[tuple[float, float]] = dataclasses.field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.homography is not None and self.hull is not None

    def reset(self):
        self.homography = None
        self.hull = None
        self.corners_px = None
        self.corners_robot_mm = None
        self.rms_mm = None
        self.candidate_points.clear()

    def clear_candidate(self):
        self.candidate_points.clear()

    def confirm_stable_target(self, u: float, v: float) -> bool:
        """要求目标在标定区域内连续3帧稳定出现，抑制反光/瞬时误检。"""
        if not self.within_calibration_hull(u, v):
            self.clear_candidate()
            return False

        self.candidate_points.append((float(u), float(v)))
        if len(self.candidate_points) > 3:
            self.candidate_points.pop(0)

        if len(self.candidate_points) < 3:
            return False

        points = np.asarray(self.candidate_points, dtype=np.float32)
        median = np.median(points, axis=0)
        deviations = np.linalg.norm(points - median, axis=1)
        return bool(np.max(deviations) <= 22.0)

    @staticmethod
    def _detect_corners(frame: np.ndarray) -> np.ndarray | None:
        # 粉色格与白色底板在HSV饱和度通道上通常更容易区分。
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        candidates = [hsv[:, :, 1], gray]

        for image in candidates:
            found, corners = cv2.findChessboardCornersSB(
                image, BOARD_PATTERN,
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if found and corners is not None and len(corners) == BOARD_PATTERN[0] * BOARD_PATTERN[1]:
                return corners.reshape(-1, 2).astype(np.float32)

        # 兼容没有SB检测成功的OpenCV构建。
        flags = (cv2.CALIB_CB_ADAPTIVE_THRESH |
                 cv2.CALIB_CB_NORMALIZE_IMAGE |
                 cv2.CALIB_CB_FILTER_QUADS)
        for image in candidates:
            found, corners = cv2.findChessboardCorners(image, BOARD_PATTERN, flags)
            if found and corners is not None and len(corners) == BOARD_PATTERN[0] * BOARD_PATTERN[1]:
                refined = cv2.cornerSubPix(
                    gray, corners.astype(np.float32), (5, 5), (-1, -1),
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
                )
                return refined.reshape(-1, 2).astype(np.float32)
        return None

    def calibrate_from_frame(self, frame: np.ndarray) -> bool:
        detected = self._detect_corners(frame)
        if detected is None:
            return False

        cols, rows = BOARD_PATTERN
        grid = detected.reshape(rows, cols, 2)

        # 规范为：第0行在画面上方，第一列在画面左侧。
        if float(grid[0, :, 1].mean()) > float(grid[-1, :, 1].mean()):
            grid = grid[::-1, ::-1, :]
        if float(grid[:, :, 0].mean(axis=0)[0]) > float(grid[:, :, 0].mean(axis=0)[-1]):
            grid = grid[:, ::-1, :]

        col_axis = grid[:, -1, :].mean(axis=0) - grid[:, 0, :].mean(axis=0)
        row_axis = grid[-1, :, :].mean(axis=0) - grid[0, :, :].mean(axis=0)
        if abs(float(col_axis[0])) <= abs(float(col_axis[1])) or abs(float(row_axis[1])) <= abs(float(row_axis[0])):
            return False  # 棋盘方向与当前已确认的摆放方向不一致，拒绝猜轴向。

        image_points = grid.reshape(-1, 2).astype(np.float32)
        center_x, center_y = BOARD_CENTER_BASE_MM
        robot_points = np.array([
            [center_x + (c - (cols - 1) / 2.0) * BOARD_SQUARE_MM,
             center_y + (r - (rows - 1) / 2.0) * BOARD_SQUARE_MM]
            for r in range(rows) for c in range(cols)
        ], dtype=np.float32)

        homography, _ = cv2.findHomography(image_points, robot_points, method=0)
        if homography is None or not np.isfinite(homography).all():
            return False

        projected = cv2.perspectiveTransform(
            image_points.reshape(-1, 1, 2), homography
        ).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((projected - robot_points) ** 2, axis=1))))
        if not np.isfinite(rms) or rms > 3.0:
            return False

        self.homography = homography
        self.corners_px = image_points.copy()
        self.corners_robot_mm = robot_points.copy()
        self.hull = cv2.convexHull(image_points.reshape(-1, 1, 2))
        self.rms_mm = rms
        return True

    def pixel_to_robot(self, u: float, v: float) -> tuple[float, float]:
        if not self.ready:
            raise RuntimeError("棋盘格尚未完成实时标定")
        point = np.array([[[u, v]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(point, self.homography).reshape(2)
        return float(mapped[0]), float(mapped[1])

    def within_calibration_hull(self, u: float, v: float) -> bool:
        if self.hull is None:
            return False
        return cv2.pointPolygonTest(self.hull, (float(u), float(v)), False) >= 0

    def as_dict(self) -> dict:
        return {
            "method": "live_chessboard_homography",
            "pattern_inner_corners_cols_rows": list(BOARD_PATTERN),
            "square_size_mm": BOARD_SQUARE_MM,
            "board_center_base_xy_mm": list(BOARD_CENTER_BASE_MM),
            "axis_convention": "columns +X to image-right; rows +Y to image-bottom",
            "homography_pixel_to_base_mm": self.homography.tolist() if self.homography is not None else None,
            "image_corners_px": self.corners_px.tolist() if self.corners_px is not None else None,
            "robot_corners_mm": self.corners_robot_mm.tolist() if self.corners_robot_mm is not None else None,
            "fit_rms_mm": self.rms_mm,
            "warning": "Temporary planar mapping. Requires unchanged camera, board and base; target must lie on the calibrated board plane."
        }


@dataclasses.dataclass(frozen=True)
class Measurement:
    status: str
    uv_px: tuple[float, float] | None = None
    robot_xy_mm: tuple[float, float] | None = None
    box_xywh: tuple[int, int, int, int] | None = None
    within_calibration_hull: bool | None = None
    frame_size_px: tuple[int, int] | None = None
    detail: str = ""

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def measure_frame(frame: np.ndarray | None, model: LiveBoardCalibration, detector=detect_red) -> Measurement:
    """只使用当前帧；先从当前棋盘格建立映射，凸包外目标不给出可用XY。"""
    if frame is None:
        return Measurement("camera_error", detail="未取得当前相机帧，所有坐标已清空")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return Measurement("invalid_frame", detail="需要原始 uint8 BGR 图像")
    size = (int(frame.shape[1]), int(frame.shape[0]))
    if size != (model.width, model.height):
        return Measurement("resolution_mismatch", frame_size_px=size,
                           detail=f"实际 {size[0]}×{size[1]}，当前程序要求 {model.width}×{model.height}；不缩放套用映射")

    if not model.ready:
        if not model.calibrate_from_frame(frame):
            return Measurement(
                "board_not_found", frame_size_px=size,
                detail="尚未识别完整7×10内角点棋盘格。请先移走红色立方体，完整露出棋盘格，再按 R 重新识别。"
            )

    try:
        detection = detector(frame)
        if detection is None:
            model.clear_candidate()
            return Measurement("no_target", frame_size_px=size,
                               detail=f"棋盘格映射已建立，拟合RMS={model.rms_mm:.2f}mm；本帧未检测到稳定红块")
        u, v = float(detection["x"]), float(detection["y"])
        x, y, w, h = (int(n) for n in detection["box"])
        if not np.isfinite([u, v]).all() or not (0 <= u < size[0] and 0 <= v < size[1]):
            raise ValueError("检测中心不在原始图像范围内")
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > size[0] or y + h > size[1]:
            raise ValueError("检测框不是有效的原始图像 xywh")

        inside = model.within_calibration_hull(u, v)
        if not inside:
            model.clear_candidate()
            return Measurement(
                "no_target", frame_size_px=size,
                detail="已忽略棋盘格标定区域外的红色误检（可能是机械臂红色部件/反光）；不输出坐标"
            )
        if not model.confirm_stable_target(u, v):
            return Measurement(
                "target_pending", (u, v), None, (x, y, w, h),
                True, size, "检测候选点尚未连续3帧稳定，暂不输出坐标"
            )
        xy = model.pixel_to_robot(u, v)
        return Measurement(
            "target", (u, v), xy, (x, y, w, h), True, size,
            f"当前棋盘格实时映射；拟合RMS={model.rms_mm:.2f}mm"
        )
    except Exception as exc:
        return Measurement("detector_error", frame_size_px=size, detail=str(exc))


def fresh_measurement(result: Measurement, captured_at: float | None, *, now: float,
                      timeout: float) -> Measurement:
    """包括相机 read 阻塞在内，无新帧超时后也不保留坐标/检测框。"""
    if captured_at is not None and now - captured_at > timeout:
        return Measurement("frame_stale", frame_size_px=result.frame_size_px,
                           detail=f"超过 {timeout:g} 秒没有新帧，坐标和检测框已清空")
    return result


def text(image, value, origin, color=(240, 240, 240), scale=0.57):
    cv2.putText(image, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_frame(frame: np.ndarray | None, result: Measurement, model: LiveBoardCalibration,
                 camera_index: int | str) -> np.ndarray:
    if frame is None:
        base = np.full((model.height, model.width, 3), 32, np.uint8)
    else:
        base = frame.copy()
    native_height = base.shape[0]
    image = cv2.copyMakeBorder(base, 0, 138, 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22))

    if model.hull is not None:
        hull = np.rint(model.hull).astype(np.int32)
        cv2.polylines(image, [hull], True, (255, 190, 0), 2, cv2.LINE_AA)
        if model.corners_px is not None:
            for point in model.corners_px:
                cv2.circle(image, tuple(np.rint(point).astype(int)), 3, (255, 190, 0), -1)

    if result.status in ("target", "target_outside_hull"):
        x, y, w, h = result.box_xywh
        u, v = result.uv_px
        inside = result.status == "target"
        color = (0, 230, 90) if inside else (0, 150, 255)
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.drawMarker(image, (round(u), round(v)), color, cv2.MARKER_CROSS, 22, 2)
        if inside and result.robot_xy_mm is not None:
            X, Y = result.robot_xy_mm
            lines = [f"Pixel (u,v) = ({u:.1f}, {v:.1f}) px",
                     f"Base (X,Y) = ({X:.2f}, {Y:.2f}) mm"]
        else:
            lines = [f"Pixel (u,v) = ({u:.1f}, {v:.1f}) px",
                     "Base (X,Y) = INVALID | outside board hull"]
        bx, by = max(4, min(x, image.shape[1] - 440)), max(48, y - 8)
        cv2.rectangle(image, (bx - 3, by - 43), (bx + 435, by + 6), (22, 22, 22), -1)
        text(image, lines[0], (bx, by - 22), color)
        text(image, lines[1], (bx, by), color)
    else:
        cv2.rectangle(image, (10, 10), (min(image.shape[1] - 10, 710), 61), (22, 22, 22), -1)
        message = "BOARD NOT CALIBRATED" if result.status == "board_not_found" else result.status.upper()
        text(image, f"{message} | Pixel: -- | Base XY: --", (22, 43), (0, 210, 255), 0.65)

    text(image, f"Camera {camera_index} | native {base.shape[1]}x{base.shape[0]} | status: {result.status}",
         (16, native_height + 26))
    if result.status == "target" and result.robot_xy_mm is not None:
        u, v = result.uv_px
        X, Y = result.robot_xy_mm
        text(image, f"u={u:.1f} px  v={v:.1f} px     X={X:.2f} mm  Y={Y:.2f} mm",
             (16, native_height + 56), (0, 230, 90), 0.67)
    elif result.status == "target_outside_hull":
        u, v = result.uv_px
        text(image, f"u={u:.1f} px  v={v:.1f} px     X=INVALID  Y=INVALID",
             (16, native_height + 56), (0, 150, 255), 0.67)
    else:
        text(image, "u=-- px  v=-- px     X=-- mm  Y=-- mm (no valid coordinates)",
             (16, native_height + 56), (0, 210, 255), 0.62)

    domain = ("LIVE BOARD HULL: valid" if result.status == "target" else
              "OUTSIDE BOARD HULL: XY INVALID" if result.status == "target_outside_hull" else
              "Board not calibrated" if not model.ready else "No valid target")
    text(image, f"{domain} | Blue outline/dots: current detected 7x10 board corners",
         (16, native_height + 84), scale=0.5)
    text(image, "Board center anchor: X=160 mm, Y=0 mm; square=15 mm. No robot motion commands.",
         (16, native_height + 112), scale=0.5)
    text(image, "Planar mapping only: camera, base and board must stay fixed; target must be on board plane.",
         (16, native_height + 130), scale=0.44)
    return image


class CameraStream:
    """后台只采集相机；单元素队列丢弃旧帧，不访问串口。"""
    def __init__(self, index: int, width: int, height: int, backend: str):
        self.index, self.width, self.height = index, width, height
        self.backend = backend
        self.stop_event = threading.Event()
        self.packets = queue.Queue(maxsize=1)
        self.thread = threading.Thread(target=self._run, daemon=True, name="camera-only")

    def publish(self, frame, detail=""):
        packet = (time.monotonic(), frame, detail)
        try:
            self.packets.get_nowait()
        except queue.Empty:
            pass
        self.packets.put_nowait(packet)

    def _run(self):
        cap = None
        try:
            backend = cv2.CAP_DSHOW if self.backend == "dshow" else cv2.CAP_MSMF
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                self.publish(None, f"无法打开相机索引 {self.index}，请检查编号或其他程序占用")
                return
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.publish(None, "相机读取失败；已清空坐标，请停止后重新打开")
                    return
                self.publish(frame)
        except Exception as exc:
            self.publish(None, str(exc))
        finally:
            if cap is not None:
                cap.release()

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()


def write_json(path: Path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(path)


def image_write(path: Path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("验证图片编码失败")
    path.write_bytes(data.tobytes())


def calibration_fingerprints() -> dict:
    manifest_path = ROOT / "calibration_result.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    matrix_path = ROOT / manifest["matrix_file"]
    paths = [manifest_path, ROOT / "calibration_config.json", *matrix_path.parent.glob("*")]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


class Session:
    def __init__(self, args):
        self.args = args
        saved_model = PlanarCalibration.from_file()  # 只读取分辨率要求；本版本不使用旧矩阵计算XY。
        self.model = LiveBoardCalibration(saved_model.width, saved_model.height)
        self.calibration_saved = False
        self.fingerprints = calibration_fingerprints()
        self.out = args.run_dir or ROOT / "realtime_runs" / datetime.now(SHANGHAI).strftime("%Y%m%d_%H%M%S_%f")
        if self.out.resolve().is_relative_to((ROOT / "outputs").resolve()):
            raise ValueError("运行输出不得写入已有标定 outputs 目录")
        self.out.mkdir(parents=True, exist_ok=False)
        manifest = json.loads((ROOT / "calibration_result.json").read_text(encoding="utf-8"))
        self.metadata = {"started_at": datetime.now(SHANGHAI).isoformat(), "camera_index": args.camera,
                         "source_mode": "archived_image" if args.image else "live_camera",
                         "source_image": str(args.image) if args.image else None,
                         "backend": args.backend, "matrix_file": manifest["matrix_file"], "matrix_sha256": manifest["matrix_sha256"],
                         "detector_provenance_file": str(ROOT / "detector_provenance.json"),
                         "calibration_files_sha256_before": self.fingerprints,
                         "chessboard_detection_performed": False, "matrix_refitted": False,
                         "saved_matrix_used_for_xy": False,
                         "live_board_parameters": {
                             "pattern_inner_corners_cols_rows": list(BOARD_PATTERN),
                             "square_size_mm": BOARD_SQUARE_MM,
                             "board_center_base_xy_mm": list(BOARD_CENTER_BASE_MM),
                             "axis_convention": "columns +X to image-right; rows +Y to image-bottom"
                         },
                         "robot_commands_sent": False, "physical_camera_identity_confirmed": False,
                         "required_frame_size_px": [self.model.width, self.model.height],
                         "stream_timeout_seconds": args.stale_timeout}
        write_json(self.out / "run_metadata.json", self.metadata)
        self.count = 0
        self.last_result = Measurement("waiting", detail="等待新帧")
        self.last_image = render_frame(None, self.last_result, self.model, args.camera)
        self.last_state = None
        self.last_log = 0.0

    def record(self, result, frame, camera_index, *, new_frame=False):
        if new_frame:
            self.count += 1
        self.last_result = result
        self.last_image = render_frame(frame, result, self.model, camera_index)
        state = {"time": datetime.now(SHANGHAI).isoformat(), "frame_count": self.count,
                 "camera_index": camera_index, **result.as_dict(), "robot_commands_sent": False}
        write_json(self.out / "latest_state.json", state)
        now = time.monotonic()
        changed = result.status != self.last_state
        if changed or now - self.last_log >= 1.0:
            with (self.out / "measurements.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(state, ensure_ascii=False) + "\n")
            self.last_log, self.last_state = now, result.status
        if self.model.ready and not self.calibration_saved:
            write_json(self.out / "live_board_calibration.json", self.model.as_dict())
            self.calibration_saved = True
            self.metadata["chessboard_detection_performed"] = True
            self.metadata["live_board_fit_rms_mm"] = self.model.rms_mm
        if new_frame and self.model.ready and not (self.out / "startup_frame.png").exists():
            image_write(self.out / "startup_frame.png", self.last_image)
            if frame is not None:
                image_write(self.out / "startup_raw.png", frame)

    def snapshot(self):
        stamp = datetime.now(SHANGHAI).strftime("%H%M%S_%f")
        path = self.out / f"verification_{stamp}.png"
        image_write(path, self.last_image)
        write_json(path.with_suffix(".json"), self.last_result.as_dict())
        return path

    def finish(self):
        after = calibration_fingerprints()
        self.metadata.update({"finished_at": datetime.now(SHANGHAI).isoformat(),
                              "frames_processed": self.count,
                              "chessboard_detection_performed": self.model.ready,
                              "live_board_fit_rms_mm": self.model.rms_mm,
                              "calibration_files_sha256_after": after,
                              "calibration_files_unchanged": after == self.fingerprints})
        write_json(self.out / "run_metadata.json", self.metadata)
        if after != self.fingerprints:
            raise RuntimeError("运行期间标定文件校验值发生变化，请检查其他程序是否改动文件")



# ===== 在旧版标准相机界面上叠加理论轨迹预演，不更换相机算法 =====
# CAD 几何 / 名义 TCP：只用于离线运动学计算，未获实机标定确认。
# 图像坐标仍由原文件的棋盘格实时单应映射和 red_cube_detector 计算。
CUBE_EDGE_MM = 30.0
L0, L1, L2, L3 = 92.5, 104.0, 74.0, 138.6445
CAD_TCP_LOCAL_X, CAD_TCP_LOCAL_Y = 2.0, -0.75
FINGER_TIP_MM, CAD_TCP_DISTANCE_MM = 167.49, 138.659
TOOL_PITCH_DEG = -64.0
SOFTWARE_PWM_MIN, SOFTWARE_PWM_MAX = 650, 2350

def rotate_clockwise_vision_xy(x: float, y: float, degree: float = 90.0):
    """J1本版顺时针90°放置映射；与V1.6已验证的逆时针映射方向相反。"""
    a = math.radians(degree)
    return (x * math.cos(a) - y * math.sin(a),
            x * math.sin(a) + y * math.cos(a))


def rotate_counterclockwise_vision_xy(x: float, y: float, degree: float = 90.0):
    """旧接口兼容函数：保留V1.6逆时针映射."""
    a = math.radians(degree)
    return (x * math.cos(a) + y * math.sin(a),
            -x * math.sin(a) + y * math.cos(a))


def solve_pose(forward_x: float, left_y: float, tcp_z: float) -> dict:
    """复现原厂两连杆解析式，并补偿 CAD 名义 TCP 的平面偏置。只计算。"""
    if not all(math.isfinite(v) for v in (forward_x, left_y, tcp_z)):
        raise ValueError("目标坐标非有限数")
    # 原厂坐标为 x=左右，y=向前
    x0, y0 = left_y, forward_x
    theta = math.atan2(x0, y0)
    for _ in range(8):
        ox = CAD_TCP_LOCAL_X * math.cos(theta) + CAD_TCP_LOCAL_Y * math.sin(theta)
        oy = -CAD_TCP_LOCAL_X * math.sin(theta) + CAD_TCP_LOCAL_Y * math.cos(theta)
        model_x, model_y = x0 - ox, y0 - oy
        theta = math.atan2(model_x, model_y)

    yaw_deg = math.degrees(theta)
    radial = math.hypot(model_x, model_y)
    alpha = math.radians(TOOL_PITCH_DEG)
    wr = radial - L3 * math.cos(alpha)
    wz = tcp_z - L0 - L3 * math.sin(alpha)
    d = math.hypot(wr, wz)

    if d < abs(L1 - L2) or d > L1 + L2:
        raise ValueError(f"不可达：肩腕距 D={d:.3f} mm")
    c_shoulder = (wr * wr + wz * wz + L1 * L1 - L2 * L2) / (2 * L1 * d)
    c_elbow = -(wr * wr + wz * wz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c_shoulder) > 1.0 + 1e-8 or abs(c_elbow) > 1.0 + 1e-8:
        raise ValueError("三角形余弦无解")
    theta5 = (
        math.acos(max(-1.0, min(1.0, wr / d))) * (-1 if wz < 0 else 1)
        + math.acos(max(-1.0, min(1.0, c_shoulder)))
    )
    theta5 = math.degrees(theta5)
    theta4 = 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, c_elbow))))
    theta3 = TOOL_PITCH_DEG - theta5 + theta4
    if not (0 <= theta5 <= 180 and -135 <= theta4 <= 135 and -90 <= theta3 <= 90):
        raise ValueError(f"原厂关节角范围不满足: shoulder={theta5:.2f}, elbow={theta4:.2f}, wrist={theta3:.2f}")

    servo_deg = [yaw_deg, theta5 - 90, theta4, theta3]
    # 原厂规定：底座 000 角度与脉宽方向相反
    pwm = [int(1500 - servo_deg[0] * 2000 / 270)]
    pwm.extend(int(1500 + a * 2000 / 270) for a in servo_deg[1:])
    if not all(SOFTWARE_PWM_MIN <= p <= SOFTWARE_PWM_MAX for p in pwm):
        raise ValueError(f"超出软件脉宽保护范围: {pwm}")

    # 用量化后的 PWM 再算一次 XYZ，看离散化产生的数学误差
    tyaw = math.radians((1500 - pwm[0]) * 270 / 2000)
    t5 = math.radians((pwm[1] - 1500) * 270 / 2000 + 90)
    t4 = math.radians((pwm[2] - 1500) * 270 / 2000)
    t3 = math.radians((pwm[3] - 1500) * 270 / 2000)
    ta = t3 + t5 - t4
    fr = L1 * math.cos(t5) + L2 * math.cos(t5 - t4) + L3 * math.cos(ta)
    fz = L0 + L1 * math.sin(t5) + L2 * math.sin(t5 - t4) + L3 * math.sin(ta)
    mx = fr * math.sin(tyaw)
    my = fr * math.cos(tyaw)
    ox = CAD_TCP_LOCAL_X * math.cos(tyaw) + CAD_TCP_LOCAL_Y * math.sin(tyaw)
    oy = -CAD_TCP_LOCAL_X * math.sin(tyaw) + CAD_TCP_LOCAL_Y * math.cos(tyaw)
    calc_forward, calc_left = my + oy, mx + ox
    error = math.dist((calc_forward, calc_left, fz), (forward_x, left_y, tcp_z))
    # 这里只近似 CAD 指尖（不包含手指开合、碰撞包络）
    finger_z = tcp_z + (FINGER_TIP_MM - CAD_TCP_DISTANCE_MM) * math.sin(alpha)
    if error > 1.0:
        raise ValueError(f"IK->FK 回代误差 > 1mm: {error:.3f}")
    if finger_z < 5.0:
        raise ValueError(f"指尖 CAD 估计离桌面不足 5mm: {finger_z:.2f}")

    return {
        "XYZ_mm": [round(forward_x, 3), round(left_y, 3), round(tcp_z, 3)],
        "shoulder_wrist_distance_mm": round(d, 3),
        "servo_deg": [round(a, 2) for a in servo_deg],
        "pwm_us": pwm,
        "FK_error_mm": round(error, 3),
        "finger_tip_estimated_z_mm": round(finger_z, 2),
    }


def solve_pose_pitch(forward_x: float, left_y: float, tcp_z: float, tool_pitch_deg: float) -> dict:
    """复现原厂两连杆解析式，并补偿 CAD 名义 TCP 的平面偏置。只计算。"""
    if not all(math.isfinite(v) for v in (forward_x, left_y, tcp_z)):
        raise ValueError("目标坐标非有限数")
    # 原厂坐标为 x=左右，y=向前
    x0, y0 = left_y, forward_x
    theta = math.atan2(x0, y0)
    for _ in range(8):
        ox = CAD_TCP_LOCAL_X * math.cos(theta) + CAD_TCP_LOCAL_Y * math.sin(theta)
        oy = -CAD_TCP_LOCAL_X * math.sin(theta) + CAD_TCP_LOCAL_Y * math.cos(theta)
        model_x, model_y = x0 - ox, y0 - oy
        theta = math.atan2(model_x, model_y)

    yaw_deg = math.degrees(theta)
    radial = math.hypot(model_x, model_y)
    alpha = math.radians(tool_pitch_deg)
    wr = radial - L3 * math.cos(alpha)
    wz = tcp_z - L0 - L3 * math.sin(alpha)
    d = math.hypot(wr, wz)

    if d < abs(L1 - L2) or d > L1 + L2:
        raise ValueError(f"不可达：肩腕距 D={d:.3f} mm")
    c_shoulder = (wr * wr + wz * wz + L1 * L1 - L2 * L2) / (2 * L1 * d)
    c_elbow = -(wr * wr + wz * wz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c_shoulder) > 1.0 + 1e-8 or abs(c_elbow) > 1.0 + 1e-8:
        raise ValueError("三角形余弦无解")
    theta5 = (
        math.acos(max(-1.0, min(1.0, wr / d))) * (-1 if wz < 0 else 1)
        + math.acos(max(-1.0, min(1.0, c_shoulder)))
    )
    theta5 = math.degrees(theta5)
    theta4 = 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, c_elbow))))
    theta3 = tool_pitch_deg - theta5 + theta4
    if not (0 <= theta5 <= 180 and -135 <= theta4 <= 135 and -90 <= theta3 <= 90):
        raise ValueError(f"原厂关节角范围不满足: shoulder={theta5:.2f}, elbow={theta4:.2f}, wrist={theta3:.2f}")

    servo_deg = [yaw_deg, theta5 - 90, theta4, theta3]
    # 原厂规定：底座 000 角度与脉宽方向相反
    pwm = [int(1500 - servo_deg[0] * 2000 / 270)]
    pwm.extend(int(1500 + a * 2000 / 270) for a in servo_deg[1:])
    if not all(SOFTWARE_PWM_MIN <= p <= SOFTWARE_PWM_MAX for p in pwm):
        raise ValueError(f"超出软件脉宽保护范围: {pwm}")

    # 用量化后的 PWM 再算一次 XYZ，看离散化产生的数学误差
    tyaw = math.radians((1500 - pwm[0]) * 270 / 2000)
    t5 = math.radians((pwm[1] - 1500) * 270 / 2000 + 90)
    t4 = math.radians((pwm[2] - 1500) * 270 / 2000)
    t3 = math.radians((pwm[3] - 1500) * 270 / 2000)
    ta = t3 + t5 - t4
    fr = L1 * math.cos(t5) + L2 * math.cos(t5 - t4) + L3 * math.cos(ta)
    fz = L0 + L1 * math.sin(t5) + L2 * math.sin(t5 - t4) + L3 * math.sin(ta)
    mx = fr * math.sin(tyaw)
    my = fr * math.cos(tyaw)
    ox = CAD_TCP_LOCAL_X * math.cos(tyaw) + CAD_TCP_LOCAL_Y * math.sin(tyaw)
    oy = -CAD_TCP_LOCAL_X * math.sin(tyaw) + CAD_TCP_LOCAL_Y * math.cos(tyaw)
    calc_forward, calc_left = my + oy, mx + ox
    error = math.dist((calc_forward, calc_left, fz), (forward_x, left_y, tcp_z))
    # 这里只近似 CAD 指尖（不包含手指开合、碰撞包络）
    finger_z = tcp_z + (FINGER_TIP_MM - CAD_TCP_DISTANCE_MM) * math.sin(alpha)
    if error > 1.0:
        raise ValueError(f"IK->FK 回代误差 > 1mm: {error:.3f}")
    if finger_z < 5.0:
        raise ValueError(f"指尖 CAD 估计离桌面不足 5mm: {finger_z:.2f}")

    return {
        "XYZ_mm": [round(forward_x, 3), round(left_y, 3), round(tcp_z, 3)],
        "shoulder_wrist_distance_mm": round(d, 3),
        "servo_deg": [round(a, 2) for a in servo_deg],
        "pwm_us": pwm,
        "FK_error_mm": round(error, 3),
        "finger_tip_estimated_z_mm": round(finger_z, 2),
    }


# ===== 首次实机执行：本次只走到红块上方 TCP Z=90mm =====
# 相机、棋盘映射、红块检测、仿真生成函数继续沿用上面的已验证版本。
# 本测试不做夹紧、不下降、不执行CW90，不自动复位。
FIRST_APPROACH_TCP_Z_MM = 90.0
APPROACH_PWM_STEP_LIMIT_US = 40
APPROACH_TIP_MIN_Z_MM = 50.0  # CAD 名义指尖相对桌面的粗略下界；不是全臂碰撞验证


def _cad_model_fk(pose):
    """用 CAD 轴心距按原厂关节约定正解到名义夹持TCP，返回(前X, 左Y, Z, 工具倾角)。"""
    q0,q1,q2,q3 = [int(pose[i]) for i in range(4)]
    yaw = math.radians((1500-q0)*270/2000)
    shoulder = math.radians((q1-1500)*270/2000+90)
    elbow = math.radians((q2-1500)*270/2000)
    wrist = math.radians((q3-1500)*270/2000)
    pitch = wrist+shoulder-elbow
    radius = L1*math.cos(shoulder)+L2*math.cos(shoulder-elbow)+L3*math.cos(pitch)
    z = L0+L1*math.sin(shoulder)+L2*math.sin(shoulder-elbow)+L3*math.sin(pitch)
    lat = radius*math.sin(yaw)
    fwd = radius*math.cos(yaw)
    ox = CAD_TCP_LOCAL_X*math.cos(yaw)+CAD_TCP_LOCAL_Y*math.sin(yaw)
    oy = -CAD_TCP_LOCAL_X*math.sin(yaw)+CAD_TCP_LOCAL_Y*math.cos(yaw)
    return fwd+oy, lat+ox, z, math.degrees(pitch)


def _pose_guard(pose):
    if set(pose) != set(range(6)) or any(type(pose[i]) is not int or not 650 <= pose[i] <= 2350 for i in range(6)):
        raise ValueError(f"软件PWM保护拒绝姿态: {pose}")
    x,y,z,pitch = _cad_model_fk(pose)
    tip_z = z + (FINGER_TIP_MM-CAD_TCP_DISTANCE_MM)*math.sin(math.radians(pitch))
    if tip_z < APPROACH_TIP_MIN_Z_MM:
        raise ValueError(f"CAD名义指尖过低: {tip_z:.2f}mm（保护线{APPROACH_TIP_MIN_Z_MM}mm）")
    return tip_z


def build_high_approach(initial, xy, poses):
    """先原厂G3/G4高位锚点，再连续规划到红块上方；先全部检查再允许任何下发。"""
    if set(initial) != set(range(6)) or any(abs(initial[i]-1500)>45 for i in range(6)):
        raise ValueError('仅允许从六路接近1500us的原厂名义初始姿态起步；当前PRAD不符，拒绝发送')
    x,y=map(float,xy)
    if not (145 <= x <= 250 and abs(y) <= 60 and all(math.isfinite(v) for v in (x,y))):
        raise ValueError('红块不在经过限制的前方工作区 (X145..250mm, abs(Y)<=60mm)')
    if set(poses) != {3,4,5,6}:
        raise ValueError('原厂动作不完整')
    # 不把 004 号工具旋转任意改变；保留当前方向。005 按原厂G4张爪值1200。
    commands=[]
    previous=dict(initial)
    def append_pulses(target,phase):
        nonlocal previous
        for i in range(6):
            if i not in target: raise ValueError('不完整目标')
        n=max(1, math.ceil(max(abs(target[i]-previous[i]) for i in range(6))/35))
        begin=dict(previous)
        for j in range(1,n+1):
            pose={i:int(round(begin[i]+(target[i]-begin[i])*j/n)) for i in range(6)}
            commands.append({'phase':phase,'pose':pose,'duration_ms':500})
        previous=dict(target)
    for group in (3,4):
        target={**poses[group],0:initial[0],4:initial[4]}
        append_pulses(target,'FACTORY_G'+str(group))
    # 计算 G4 所处的真实 CAD 名义TCP模型位置；不将G4误认为已到目标。
    x0,y0,z0,alpha0=_cad_model_fk(previous)
    target_xyz=(x,y,FIRST_APPROACH_TCP_Z_MM)
    count=max(1, math.ceil(math.dist((x0,y0,z0),target_xyz)/5))
    for j in range(1,count+1):
        t=j/count
        px=x0+(x-x0)*t
        py=y0+(y-y0)*t
        pz=z0+(FIRST_APPROACH_TCP_Z_MM-z0)*t
        pitch=alpha0+(TOOL_PITCH_DEG-alpha0)*t
        solution=solve_pose_pitch(px,py,pz,pitch)
        target={0:int(solution['pwm_us'][0]),1:int(solution['pwm_us'][1]),
                2:int(solution['pwm_us'][2]),3:int(solution['pwm_us'][3]),
                4:initial[4],5:poses[4][5]}
        commands.append({'phase':'HIGH_APPROACH','pose':target,'duration_ms':550,
                         'nominal_tcp_xyz_mm':[round(px,2),round(py,2),round(pz,2)]})
        previous=dict(target)
    if not commands:
        raise ValueError('没有产生运动路径')
    before=dict(initial)
    min_tip=float('inf')
    max_step=0
    for cmd in commands:
        pose=cmd['pose']
        tip=_pose_guard(pose)
        min_tip=min(min_tip,tip)
        step=max(abs(pose[i]-before[i]) for i in range(6))
        if step > APPROACH_PWM_STEP_LIMIT_US:
            raise ValueError(f"单段脉宽变化{step}us 超限；所有命令已阻止")
        max_step=max(max_step,step)
        before=pose
    end=commands[-1]['pose']
    final_xyz=_cad_model_fk(end)
    if math.dist(final_xyz[:3],target_xyz)>1.0:
        raise ValueError('最终IK->FK回代误差超过1mm')
    return {'start_prad':dict(initial),'target_xy_mm':[x,y],
            'target_tcp_z_mm':FIRST_APPROACH_TCP_Z_MM,
            'start_cad_xyz_mm':[round(x0,2),round(y0,2),round(z0,2)],
            'final_cad_xyz_mm':[round(v,2) for v in final_xyz[:3]],
            'min_estimated_tip_z_mm':round(min_tip,2),
            'max_adjacent_pwm_delta_us':max_step,
            'commands':commands,
            'end_pose_pwm':end,
            'grasp_or_rotation_commands_sent':False,
            'important_limit':'只校验名义CAD指尖和关节软件PWM；未证明全臂避碰、真实TCP/舵机方向。执行必须人工确认。'}



def generate_cycle(x: float, y: float) -> list[dict]:
    """完整任务状态机的理论目标：放置区和真实复位路径仍待验收。"""
    # 沿用旧工程程序的抓取工作区约束；旋转到右侧只做数学预演，不视为安全工作区。
    if not (145.0 <= x <= 250.0 and abs(y) <= 60.0):
        raise ValueError(f"抓取位置 X={x:.1f},Y={y:.1f} 超出旧软件允许的抓取区")
    items = []

    def point(state, px, py, z):
        items.append({"state": state, **solve_pose(px, py, z)})

    # 在目标方块正上方按 5mm 高度步长接近，以免 PWM 突跳。
    for z in range(90, 39, -5):
        point("APPROACH" if z >= 70 else "DESCEND", x, y, z)
    items.append({"state": "GRIP_CLOSE", "action": "005 CLOSE (not sent)"})
    for z in range(45, 91, 5):
        point("LIFT", x, y, z)

    # 在抬高姿态按 10° 逐点旋转，最终顺时针转满 90°
    for a in range(10, 91, 10):
        xr, yr = rotate_clockwise_vision_xy(x, y, a)
        point(f"ROTATE_CW_{a}DEG", xr, yr, 90)
    drop_x, drop_y = rotate_clockwise_vision_xy(x, y, 90)

    # 移动到放置点上方后，逐步下降；不得从高处直接松爪跌落
    for z in range(85, 39, -5):
        point("PLACE_DESCEND", drop_x, drop_y, z)
    items.append({"state": "GRIP_OPEN", "action": "005 OPEN (not sent)"})
    for z in range(45, 91, 5):
        point("PLACE_RETREAT", drop_x, drop_y, z)

    # 底座转回抓取方向；真正复位到原厂起始姿态需实机确定
    for a in range(80, -1, -10):
        xr, yr = rotate_clockwise_vision_xy(x, y, a)
        point(f"ROTATE_BACK_{a}DEG", xr, yr, 90)
    items.append({"state": "HOME_PENDING",
                  "action": "须核对当前PRAD和原厂安全起始姿态，不能假设已回零"})
    return items



def trajectory_preview(session: Session, xy: tuple[float, float], cycle_num: int) -> str:
    """只计算和保存方案；绝不访问串口，不调用机械臂。"""
    x, y = map(float, xy)
    points = generate_cycle(x, y)
    drop_x, drop_y = rotate_clockwise_vision_xy(x, y)
    max_fk = max((item.get('FK_error_mm', 0) for item in points), default=0)
    pwm_pts = [item['pwm_us'] for item in points if 'pwm_us' in item]
    max_step_pwm = max((max(abs(a-b) for a,b in zip(pa,pb))
                        for pa,pb in zip(pwm_pts,pwm_pts[1:])), default=0)
    result = {
        'mode': 'CAMERA_ONLY / NO_SERIAL / NO_REAL_MOTION',
        'cycle': cycle_num,
        'detector': 'red_cube_detector.detect_red',
        'calibration': 'realtime chessboard 7x10, square 15mm, board center (160,0)mm',
        'calibration_rms_training_mm': session.model.rms_mm,
        'camera_height_and_cube_top_parallax_corrected': False,
        'note': ('XY沿用原版棋盘格平面映射，30mm方块顶面视差尚未补偿。'
                 '这是一条待核验的预演轨迹，不代表实机抓取可行或安全。'),
        'pick_xy_mm': [x, y],
        'base_distance_mm': math.hypot(x,y),
        'drop_xy_mm': [drop_x,drop_y],
        'max_fk_roundtrip_mm': max_fk,
        'max_adjacent_pwm_delta_us': max_step_pwm,
        'requires_validation': ['TCP', '舵机零位', 'CW方向', '放置区', '复位姿态', '全臂碰撞'],
        'steps': points,
    }
    save_path = session.out / f'cycle_{cycle_num:03d}_trajectory_preview.json'
    write_json(save_path, result)
    print(f"\n[实时红块] X={x:.2f} Y={y:.2f} mm, 距底座={math.hypot(x,y):.2f} mm", flush=True)
    print(f"[理论CW90°放置点] X={drop_x:.2f} Y={drop_y:.2f} mm", flush=True)
    print(f"[数学验证] {len(pwm_pts)}点，最大FK误差={max_fk:.3f}mm，最大相邻PWM变化={max_step_pwm}us", flush=True)
    for step in points:
        if step['state'] in ('APPROACH','DESCEND','GRIP_CLOSE','GRIP_OPEN','HOME_PENDING','ROTATE_CW_90DEG'):
            if 'pwm_us' in step:
                print(f"  {step['state']} XYZ={step['XYZ_mm']} PWM={step['pwm_us']} 角度={step['servo_deg']}", flush=True)
            else:
                print(f"  {step['state']} {step['action']}", flush=True)
    print(f"[已保存] {save_path}  [运动包=0]\n", flush=True)
    return (f'第{cycle_num}次预演: XY=({x:.1f},{y:.1f})mm, 距离={math.hypot(x,y):.1f}mm; '
            f'CW90°→({drop_x:.1f},{drop_y:.1f}); {len(pwm_pts)}个理论点, FK最大误差{max_fk:.3f}mm')


def run_gui(session: Session):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(WINDOW_TITLE)
    root.configure(bg="#171c23")
    controls = ttk.Frame(root, padding=8)
    controls.pack(fill="x")
    ttk.Label(controls, text="相机索引：").pack(side="left")
    camera_var = tk.StringVar(value=str(session.args.camera))
    camera_choice = ttk.Combobox(controls, textvariable=camera_var, values=["0", "1", "2", "3"], width=4, state="readonly")
    camera_choice.pack(side="left", padx=(0, 10))
    status_var = tk.StringVar(value="等待新帧")
    coordinate_var = tk.StringVar(value="像素 u=--，v=--    底座 X=-- mm，Y=-- mm")
    # 额外显示理论抓放状态，原来的相机窗口和像素/XYZ显示均保留。
    mission_var = tk.StringVar(value="等待稳定红块；仅点击人工确认按钮才可能执行一次高位对准")
    mission = {'latched': False, 'points': [], 'missing': 0, 'count': 0}

    # 实机只允许一次主动触发；后台线程发包，Tk界面仍可响应“停止发送”。
    motion_stop = threading.Event()
    motion_events = queue.Queue()
    motion_active = False
    motion_used = False
    target_history = deque(maxlen=5)
    live_measurement = {'xy': None, 'at': 0.0, 'frame_at': 0.0}
    live_lock = threading.Lock()


    def _motion_worker(target_xy):
        """只有用户点击确认才会进入；任何预检失败都不得发送运动。"""
        robot=None
        submitted=0
        info={'mode':'ONE_SHOT_HIGH_APPROACH_ONLY','target_xy_mm':list(target_xy),
              'uart_batches_submitted':0, 'status':'STARTED'}
        logpath=session.out / ('actual_high_approach_'+datetime.now().strftime('%H%M%S')+'.json')
        try:
            poses, source=load_factory_data()
            port=find_ch340_port()
            motion_events.put('CONNECT '+port+' | 只读PRAD，开始规划')
            robot=ESP32Link(port)
            a=robot.all_positions()
            b=robot.all_positions()
            if max(abs(a[i]-b[i]) for i in range(6))>15:
                raise RuntimeError('两次六路PRAD回读差异超过15us；拒绝运动')
            plan=build_high_approach(b,target_xy,poses)
            info.update({'factory_source':source,'port':port,'plan':plan})
            write_json(logpath,info)
            print('[实机预检] 当前PRAD=',b,'目标=',target_xy,
                  '点数=',len(plan['commands']),
                  '最大单次变化=',plan['max_adjacent_pwm_delta_us'],'us',flush=True)
            # 连接后再次确认相机有新帧，且原目标没有被移动。
            with live_lock:
                now=time.monotonic()
                frame_age=now-live_measurement['frame_at']
                last_xy=live_measurement['xy']
                target_age=now-live_measurement['at']
            if frame_age>1.2 or target_age>1.2 or last_xy is None or math.dist(last_xy,target_xy)>4.0:
                raise RuntimeError('串口连接后，相机目标已过期或移动超过4mm；拒绝运动')
            if motion_stop.is_set():
                raise InterruptedError('操作者已取消')
            motion_events.put('首次真实移动：G3 → G4 → 红块上方Z90mm')
            phase=None
            for index,cmd in enumerate(plan['commands'],1):
                if motion_stop.is_set():
                    raise InterruptedError('操作者请求停止')
                # 实机动作过程中红块可能被夹爪遮挡，只检查相机持续出新帧，不追踪被挡住的红块。
                with live_lock:
                    frame_age=time.monotonic()-live_measurement['frame_at']
                if frame_age>2.0:
                    raise RuntimeError('相机超过2秒没有新画面；停止后续运动')
                # 目标行经全部预检后才允许发送6路PWM；每段至多40us。
                if cmd['phase']!=phase:
                    phase=cmd['phase']
                    motion_events.put(f'执行阶段：{phase}  ({index}/{len(plan["commands"])})')
                robot.move(cmd['pose'],cmd['duration_ms'])
                submitted+=1
                info['uart_batches_submitted']=submitted
                info['last_command_phase']=phase
                info['last_command_pose']=cmd['pose']
                write_json(logpath,info)
                deadline=time.monotonic()+cmd['duration_ms']/1000+0.1
                while time.monotonic()<deadline:
                    if motion_stop.is_set():
                        raise InterruptedError('操作者请求停止')
                    time.sleep(0.04)
                if index==len(plan['commands']) or plan['commands'][index]['phase']!=phase:
                    feedback=robot.all_positions()
                    if max(abs(feedback[i]-cmd['pose'][i]) for i in range(6))>80:
                        raise RuntimeError(f'阶段结束PRAD偏差过大: 当前{feedback} 目标{cmd["pose"]}')
            info['end_prad']=robot.all_positions()
            info['status']='HIGH_APPROACH_SENT_AND_READBACK_OK_NOT_VISUALLY_VERIFIED'
            write_json(logpath,info)
            motion_events.put('完成：已停在红块上方；请目测偏差，不会下降/夹取/旋转')
            print('[高位对准完成] 运动已停止，PRAD=',info['end_prad'],flush=True)
        except BaseException as exc:
            info['status']='STOPPED_OR_FAILED'
            info['reason']=str(exc)
            info['uart_batches_submitted']=submitted
            write_json(logpath,info)
            print('[高位对准停止]',repr(exc),'已发送批数=',submitted,flush=True)
            motion_events.put('STOP/ERROR: '+str(exc)+'；切断舵机电源以处理失控或碰撞')
            if robot is not None and submitted:
                robot.stop()  # 发送停机请求不等于已切断物理供电
        finally:
            if robot is not None:
                robot.close()
            motion_events.put(('DONE',submitted))

    def execute_once():
        nonlocal motion_active, motion_used
        from tkinter import messagebox
        if not session.args.execute_approach:
            return
        if motion_used or motion_active:
            return
        with live_lock:
            xy=live_measurement['xy']
            age=time.monotonic()-live_measurement['at']
            frame_age=time.monotonic()-live_measurement['frame_at']
        if xy is None or age>0.8 or frame_age>0.8 or len(target_history)<3 or max(math.dist(t,xy) for t in target_history)>3:
            messagebox.showwarning('目标未稳定','请先用标准相机稳定识别红块，且棋盘格不能移动。')
            return
        if not (145<=xy[0]<=250 and abs(xy[1])<=60):
            messagebox.showwarning('目标超范围','超出旧工程预设的前方抓取工作区，禁止实机运动。')
            return
        if not messagebox.askyesno('首次真实高位对准确认',
             f'目标X={xy[0]:.1f} Y={xy[1]:.1f} mm，计划只到名义TCP Z=90mm。\n\n'
             '此动作会真实转动J1！请确认机器人周围已清空，手远离工作区，电源可随时切断。\n'
             '本程序的STOP只能停止后续发送，不能替代硬件急停。\n\n是否开始？'):
            return
        motion_used=True
        motion_active=True
        motion_stop.clear()
        exec_btn.configure(state='disabled')
        stop_motion_btn.configure(state='normal')
        threading.Thread(target=_motion_worker,args=(tuple(xy),),daemon=True,name='j1-once-approach').start()

    def request_motion_stop():
        motion_stop.set()
        mission_var.set('已请求停止后续动作；如出现异常，请立即切断舵机电源！')
        print('[STOP REQUEST] 操作者按下停止按钮',flush=True)

    def reset_mission():
        target_history.clear()
        mission['latched'] = False
        mission['points'].clear()
        mission['missing'] = 0
        mission_var.set("轨迹预演等待红块｜不发送舵机指令")

    def handle_target_for_preview(measurement: Measurement):
        """仅新相机帧触发；同一方块不重复计算，移走后才能识别下一块。"""
        if motion_used:
            return  # 一旦人工执行过，禁止继续自动准备新一轮轨迹
        if measurement.status == 'target' and measurement.robot_xy_mm:
            mission['missing'] = 0
            if mission['latched']:
                return
            xy = measurement.robot_xy_mm
            mission['points'].append(xy)
            mission['points'][:] = mission['points'][-3:]
            if len(mission['points']) < 3:
                return
            if max(math.dist(p, xy) for p in mission['points']) > 3.0:
                return
            mission['latched'] = True
            mission['count'] += 1
            try:
                message = trajectory_preview(session, xy, mission['count'])
                mission_var.set(message + '｜仅预演')
            except (ValueError, ArithmeticError) as exc:
                mission_var.set(f"轨迹被阻止：{exc}；移走红块后可重试")
                print(f"[轨迹预演拒绝] {exc}", flush=True)
        elif measurement.status in ('no_target', 'board_not_found'):
            mission['points'].clear()
            mission['missing'] += 1
            if mission['missing'] >= 12 and mission['latched']:
                mission['latched'] = False
                mission_var.set('红块已离开，等待下一块｜只计算不运动')

    image_view = tk.Label(root, bg="#171c23")
    image_view.pack()
    ttk.Label(root, textvariable=coordinate_var, font=("Microsoft YaHei UI", 13)).pack(anchor="w", padx=10, pady=4)
    ttk.Label(root, textvariable=status_var, wraplength=1200).pack(anchor="w", padx=10, pady=3)
    ttk.Label(root, textvariable=mission_var, font=("Microsoft YaHei UI", 11), wraplength=1200).pack(anchor="w", padx=10, pady=4)
    ttk.Label(root, text="先识别棋盘格，再放红块；本次仅高位对准，绝不下降夹取或旋转。硬件异常请切断舵机电源。").pack(anchor="w", padx=10, pady=(0, 8))
    stream = None
    last_raw, captured_at, result = None, None, Measurement("waiting", detail="等待相机启动")
    closed = False
    zoom_window = None
    zoom_label = None
    zoom_photo = None

    def close_zoom(event=None):
        nonlocal zoom_window, zoom_label, zoom_photo
        if zoom_window is not None:
            try:
                zoom_window.destroy()
            except tk.TclError:
                pass
        zoom_window = None
        zoom_label = None
        zoom_photo = None
        return "break"

    def update_zoom(image):
        nonlocal zoom_photo
        if zoom_window is None or zoom_label is None or image is None:
            return

        screen_w = max(1, root.winfo_screenwidth() - 20)
        screen_h = max(1, root.winfo_screenheight() - 20)
        ratio = min(1.0, screen_w / image.shape[1],
                    screen_h / image.shape[0])

        view = image
        if ratio < 1.0:
            view = cv2.resize(
                image,
                (max(1, round(image.shape[1] * ratio)),
                 max(1, round(image.shape[0] * ratio))),
                interpolation=cv2.INTER_AREA
            )

        ok, encoded = cv2.imencode(
            ".png", view, [cv2.IMWRITE_PNG_COMPRESSION, 1]
        )
        if not ok:
            return

        zoom_photo = tk.PhotoImage(
            data=encoded.tobytes(), format="png"
        )
        zoom_label.configure(image=zoom_photo)
        zoom_label.image = zoom_photo

    def open_zoom(event=None):
        nonlocal zoom_window, zoom_label

        if zoom_window is not None:
            return "break"

        zoom_window = tk.Toplevel(root)
        zoom_window.configure(bg="#000000")
        zoom_window.attributes("-fullscreen", True)

        zoom_label = tk.Label(zoom_window, bg="#000000", bd=0)
        zoom_label.pack(fill="both", expand=True)

        zoom_window.bind("<Escape>", close_zoom)
        zoom_window.bind("<F11>", close_zoom)
        zoom_window.bind("<Double-Button-1>", close_zoom)
        zoom_window.protocol("WM_DELETE_WINDOW", close_zoom)

        update_zoom(session.last_image)
        return "break"

    image_view.bind("<Double-Button-1>", open_zoom)
    max_width = min(1280, root.winfo_screenwidth() - 40)
    max_height = max(300, root.winfo_screenheight() - 190)

    def display(current, raw, *, new_frame=False):
        actual_camera = stream.index if stream is not None else int(camera_var.get())
        session.record(current, raw, actual_camera, new_frame=new_frame)
        image = session.last_image
        ratio = min(1.0, max_width / image.shape[1], max_height / image.shape[0])
        if ratio < 1.0:
            image = cv2.resize(image, (round(image.shape[1] * ratio), round(image.shape[0] * ratio)), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError("窗口图片编码失败")
        photo = tk.PhotoImage(data=encoded.tobytes(), format="png")
        image_view.configure(image=photo)
        image_view.image = photo
        update_zoom(session.last_image)
        if current.status == "target":
            u, v = current.uv_px
            X, Y = current.robot_xy_mm
            coordinate_var.set(f"像素 u={u:.1f} px，v={v:.1f} px    底座 X={X:.2f} mm，Y={Y:.2f} mm")
        else:
            coordinate_var.set("像素 u=-- px，v=-- px    底座 X=-- mm，Y=-- mm")
        status_var.set(f"{current.status}：{current.detail}    保存位置：{session.out}")

    def recalibrate_board(_event=None):
        nonlocal last_raw, captured_at, result
        if motion_active:
            request_motion_stop()  # 运行中按R会停止后续运动，而不是允许换标定
            return 'break'
        session.model.reset()
        session.calibration_saved = False
        reset_mission()
        last_raw, captured_at = None, None
        result = Measurement(
            "board_not_found",
            detail="已清除本次临时映射。请移走红块并完整露出棋盘格，程序将重新识别。"
        )
        display(result, None)
        return "break"

    def camera_changed(_event=None):
        if motion_active:
            request_motion_stop()
            return
        session.model.reset()
        session.calibration_saved = False
        reset_mission()
        stop()

    def stop():
        nonlocal last_raw, captured_at, result
        if motion_active:
            request_motion_stop()
        if stream is not None:
            stream.stop()
        last_raw, captured_at = None, None
        result = Measurement("stopped", detail="相机采集已停止，坐标已清空")
        display(result, None)

    def start():
        nonlocal stream, last_raw, captured_at, result
        if stream is not None:
            stream.stop()
            stream.thread.join(timeout=0.5)
            if stream.thread.is_alive():
                status_var.set("旧相机仍在关闭，坐标已清空；稍后再按开始。")
                last_raw, captured_at = None, None
                result = Measurement("waiting", detail="等待旧相机关闭")
                display(result, None)
                return
        last_raw, captured_at = None, None
        result = Measurement("waiting", detail="正在打开所选相机，尚无有效坐标")
        display(result, None)
        stream = CameraStream(int(camera_var.get()), session.model.width, session.model.height, session.args.backend)
        stream.start()

    def save(_event=None):
        nonlocal result
        result = fresh_measurement(result, captured_at, now=time.monotonic(), timeout=session.args.stale_timeout)
        display(result, last_raw)
        path = session.snapshot()
        status_var.set(f"已保存当前验证图与坐标：{path}")

    def close(_event=None):
        nonlocal closed
        if motion_active:
            request_motion_stop()
            mission_var.set('运动过程中关闭窗口只会请求停止；请等停止报告或切断机械臂动力电源。')
            return
        closed = True
        if stream is not None:
            stream.stop()
        root.destroy()

    def poll():
        nonlocal last_raw, captured_at, result
        if closed:
            return
        packet = None
        if stream is not None and not stream.stop_event.is_set():
            try:
                packet = stream.packets.get_nowait()
            except queue.Empty:
                pass
        if packet is not None:
            captured_at, last_raw, error = packet
            result = (Measurement("camera_error", detail=error) if last_raw is None
                      else measure_frame(last_raw, session.model))
            result = fresh_measurement(result, captured_at, now=time.monotonic(), timeout=session.args.stale_timeout)
            with live_lock:
                live_measurement['frame_at'] = time.monotonic() if last_raw is not None else 0.0
                if result.status == 'target' and result.robot_xy_mm is not None:
                    live_measurement['xy'] = tuple(result.robot_xy_mm)
                    live_measurement['at'] = time.monotonic()
                    target_history.append(tuple(result.robot_xy_mm))
                else:
                    live_measurement['xy'] = None
                    target_history.clear()
            if last_raw is not None:
                handle_target_for_preview(result)
            display(result, last_raw, new_frame=last_raw is not None)
        else:
            current = fresh_measurement(result, captured_at, now=time.monotonic(), timeout=session.args.stale_timeout)
            if current != result:
                result = current
                display(result, last_raw)
        nonlocal motion_active
        try:
            while True:
                event=motion_events.get_nowait()
                if isinstance(event,tuple) and event[0]=='DONE':
                    motion_active=False
                    stop_motion_btn.configure(state='disabled')
                    mission_var.set('本次实机测试结束，禁止自动重试。观察末端位置并反馈。')
                else:
                    mission_var.set('实机：'+str(event))
        except queue.Empty:
            pass
        root.after(60, poll)

    exec_btn = ttk.Button(controls, text="人工确认：执行一次高位对准", command=execute_once)
    exec_btn.pack(side="left", padx=4)
    if not session.args.execute_approach:
        exec_btn.configure(state='disabled')
    stop_motion_btn = ttk.Button(controls, text="停止后续发送 / 请备好物理断电", command=request_motion_stop)
    stop_motion_btn.pack(side="left", padx=4)
    stop_motion_btn.configure(state='disabled')

    ttk.Button(controls, text="开始 / 切换相机", command=start).pack(side="left", padx=4)
    ttk.Button(controls, text="重新识别棋盘格 (R)", command=recalibrate_board).pack(side="left", padx=4)
    ttk.Button(controls, text="停止采集", command=stop).pack(side="left", padx=4)
    ttk.Button(controls, text="保存当前画面 (S)", command=save).pack(side="left", padx=4)
    ttk.Button(controls, text="退出 (Q / Esc)", command=close).pack(side="right")
    root.bind("<Escape>", close)
    root.bind("q", close)
    root.bind("Q", close)
    root.bind("s", save)
    root.bind("r", recalibrate_board)
    root.bind("R", recalibrate_board)
    root.bind("S", save)
    # 尚未按“开始”时下拉选项不能冒充已打开的相机；切换立即清空旧坐标。
    camera_choice.bind("<<ComboboxSelected>>", camera_changed)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(100, start)
    root.after(160, poll)
    root.mainloop()


def run_headless(session: Session):
    stream = CameraStream(session.args.camera, session.model.width, session.model.height, session.args.backend)
    stream.start()
    started = time.monotonic()
    raw, captured_at, result = None, None, Measurement("waiting", detail="等待相机")
    try:
        while session.count < session.args.frames and time.monotonic() - started < session.args.seconds:
            try:
                captured_at, raw, error = stream.packets.get(timeout=0.1)
            except queue.Empty:
                current = fresh_measurement(result, captured_at, now=time.monotonic(), timeout=session.args.stale_timeout)
                if current != result:
                    result = current
                    session.record(result, raw, session.args.camera)
                continue
            result = Measurement("camera_error", detail=error) if raw is None else measure_frame(raw, session.model)
            result = fresh_measurement(result, captured_at, now=time.monotonic(), timeout=session.args.stale_timeout)
            session.record(result, raw, session.args.camera, new_frame=raw is not None)
            if raw is None:
                break
        session.snapshot()
    finally:
        stream.stop()
        stream.thread.join(timeout=1.0)


def main() -> int:
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="相机索引，默认0；须核实是标定时同一相机")
    parser.add_argument("--backend", choices=["dshow", "msmf"], default="dshow")
    parser.add_argument("--execute-approach", action="store_true", help="人工确认后只执行一次TCP Z90mm高位对准")
    parser.add_argument("--probe-link", action="store_true", help="只读检测串口与六路PRAD；不打开相机、不发运动指令")
    parser.add_argument("--self-test", action="store_true", help="只测离线规划，不连接相机/串口")
    parser.add_argument("--stale-timeout", type=float, default=0.75)
    parser.add_argument("--run-dir", type=Path, help="新的运行结果目录，不得指向已有目录或标定outputs")
    parser.add_argument("--headless", action="store_true", help="相机短时验证，不打开GUI")
    parser.add_argument("--frames", type=int, default=60, help="headless最多处理帧数")
    parser.add_argument("--seconds", type=float, default=15.0, help="headless最长秒数")
    parser.add_argument("--image", type=Path, help="用真实历史图片验证同一处理流程，不打开相机")
    args = parser.parse_args()
    if args.camera < 0 or args.stale_timeout <= 0 or args.frames <= 0 or args.seconds <= 0:
        parser.error("相机索引必须非负，超时和帧数必须为正")
    if args.probe_link:
        robot = None
        try:
            port = find_ch340_port()
            print(f"[LINK TEST] 找到串口 {port}，仅回读PRAD，不发送运动指令", flush=True)
            robot = ESP32Link(port)
            positions = robot.all_positions()
            print(f"[PROBE] {positions}", flush=True)
            print("[PASS] 串口通信读取成功；运动包=0", flush=True)
            return 0
        except Exception as exc:
            print(f"[FAIL] 只读串口检查失败：{exc}", file=sys.stderr, flush=True)
            return 2
        finally:
            if robot is not None:
                robot.close()
    if args.self_test:
        poses, origin = load_factory_data()
        current={0:1487,1:1507,2:1496,3:1497,4:1494,5:1533}
        plan=build_high_approach(current,(169.22,0.95),poses)
        print('[SELF-TEST] 原厂数据:',origin)
        print('[SELF-TEST] 点数:',len(plan['commands']))
        print('[SELF-TEST] 最终PWM:',plan['end_pose_pwm'])
        print('[SELF-TEST] 名义TCP:',plan['final_cad_xyz_mm'])
        print('[SELF-TEST] 最低名义指尖Z:',plan['min_estimated_tip_z_mm'])
        print('[SELF-TEST] 最大相邻PWM差:',plan['max_adjacent_pwm_delta_us'])
        print('[SELF-TEST] 运动包=0')
        return 0
    session = None
    try:
        session = Session(args)
        if args.image:
            frame = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            session.record(measure_frame(frame, session.model), frame, "archived_image", new_frame=frame is not None)
            session.snapshot()
        elif args.headless:
            run_headless(session)
        else:
            run_gui(session)
        return 0 if session.last_result.status not in ("camera_error", "invalid_frame", "resolution_mismatch", "detector_error", "waiting", "frame_stale", "board_not_found") else 2
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        if sys.stderr is not None:
            print(f"实时坐标验证停止：{exc}", file=sys.stderr)
        return 2
    finally:
        if session is not None:
            session.finish()
            if sys.stdout is not None:
                print(json.dumps({"run_directory": str(session.out), "frames_processed": session.count,
                                  "last_measurement": session.last_result.as_dict(),
                                  "calibration_files_unchanged": session.metadata.get("calibration_files_unchanged"),
                                  "motion_requires_separate_log_check": bool(args.execute_approach)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
