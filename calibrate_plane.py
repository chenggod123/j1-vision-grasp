"""J1 USB 相机平面标定：只读取图像/数组和写入本项目结果，无设备控制接口。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def image_read(path: Path) -> np.ndarray:
    # imread 在部分 Windows/OpenCV 版本不支持中文路径。
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"不能解码图片：{path}")
    return img


def image_write(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"不能编码图片：{path}")
    path.write_bytes(encoded.tobytes())


def project(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    points = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ H.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-12):
        raise ValueError("投影分母接近零，不能计算坐标。")
    result = homogeneous[:, :2] / homogeneous[:, 2:3]
    if not np.isfinite(result).all():
        raise ValueError("投影产生非有限坐标。")
    return result


def residual_summary(predicted: np.ndarray, reference: np.ndarray) -> dict:
    distance = np.linalg.norm(predicted - reference, axis=1)
    return {
        "count": int(len(distance)),
        "rms": float(np.sqrt(np.mean(distance ** 2))),
        "mean": float(np.mean(distance)),
        "max": float(np.max(distance)),
    }


def load_data(config: dict) -> dict:
    source = Path(config["source_directory"]).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"真实数据目录不存在或不可访问：{source}")
    # 明确指定文件；缺失时停止，不静默换用旧数据。
    npz = source / config["preferred_npz"]
    if not npz.is_file():
        raise FileNotFoundError(f"指定 NPZ 不存在：{npz}")
    stamp = npz.stem.removeprefix("chessboard_")
    raw = source / f"chessboard_raw_{stamp}.png"
    preview = source / f"chessboard_{stamp}.png"
    if not raw.is_file():
        raise FileNotFoundError(f"对应的原始图片不存在：{raw}")
    paths = [npz, raw] + ([preview] if preview.is_file() else [])
    hashes = {str(p): sha256(p) for p in paths}
    with np.load(npz, allow_pickle=False) as saved:
        required = {"corners", "pattern", "square_mm", "image_width", "image_height"}
        if not required.issubset(saved.files):
            raise ValueError(f"NPZ 缺少字段：{sorted(required - set(saved.files))}")
        arrays = {key: saved[key].copy() for key in saved.files}
    schema = {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()}
    columns, rows = map(int, config["inner_corners_columns_rows"])
    square = float(config["square_size_mm"])
    if columns < 2 or rows < 2 or square <= 0:
        raise ValueError("角点数量和格子尺寸必须为正，两个方向至少各有两个角点。")
    if list(config["squares_columns_rows"]) != [columns + 1, rows + 1]:
        raise ValueError("外框格子数必须比每个方向内角点数多 1。")
    if np.asarray(arrays["pattern"]).shape != (2,):
        raise ValueError("NPZ pattern 必须包含 [列数, 行数]。")
    if not np.array_equal(arrays["pattern"], [columns, rows]):
        raise ValueError(f"NPZ pattern 与配置不一致：{arrays['pattern'].tolist()}")
    for key in ("square_mm", "image_width", "image_height"):
        if arrays[key].shape != ():
            raise ValueError(f"NPZ {key} 应为标量。")
    if not np.isclose(float(arrays["square_mm"]), square, rtol=0, atol=1e-9):
        raise ValueError(f"NPZ 格子尺寸 {float(arrays['square_mm'])} 与配置 {square} 不一致。")
    image_size = list(config["expected_image_size_px"])
    if [int(arrays["image_width"]), int(arrays["image_height"])] != image_size:
        raise ValueError("NPZ 图像尺寸与配置不一致。")
    corners = np.asarray(arrays["corners"], dtype=np.float64)
    if corners.shape == (columns * rows, 1, 2):
        corners = corners[:, 0, :]
    if corners.shape != (columns * rows, 2):
        raise ValueError(f"角点形状错误：{corners.shape}，预期 {(columns * rows, 2)}。")
    if not np.isfinite(corners).all():
        raise ValueError("角点包含 NaN 或无穷大。")
    if len(np.unique(corners, axis=0)) != columns * rows:
        raise ValueError("角点存在重复。")
    width, height = image_size
    if not ((corners[:, 0] >= 0).all() and (corners[:, 0] < width).all()
            and (corners[:, 1] >= 0).all() and (corners[:, 1] < height).all()):
        raise ValueError("存在超出图像范围的角点。")
    image = image_read(raw)
    if [image.shape[1], image.shape[0]] != image_size:
        raise ValueError(f"原图尺寸 {image.shape[1]}×{image.shape[0]} 与配置不一致。")
    preview_size = None
    if preview.is_file():
        preview_image = image_read(preview)
        preview_size = [int(preview_image.shape[1]), int(preview_image.shape[0])]
        if preview_size != image_size:
            raise ValueError("同时间戳预览图片尺寸与原图不一致。")
    # 保留保存文件的顺序，不按图像 x/y 重新排序。
    grid = corners.reshape(rows, columns, 2)
    along_columns = np.diff(grid, axis=1)
    along_rows = np.diff(grid, axis=0)
    dc = along_columns[:-1]
    dr = along_rows[:, :-1]
    cross = dc[..., 0] * dr[..., 1] - dc[..., 1] * dr[..., 0]
    if (np.abs(cross) < 1e-6).any() or not ((cross > 0).all() or (cross < 0).all()):
        raise ValueError("角点网格折叠/顺序不连续，不能直接用于标定。")
    column_id, row_id = np.meshgrid(np.arange(columns), np.arange(rows))
    local_mm = np.column_stack((
        (column_id.ravel() - (columns - 1) / 2) * square,
        (row_id.ravel() - (rows - 1) / 2) * square,
    ))
    return {
        "source": source, "npz": npz, "raw": raw, "preview": preview,
        "paths": paths, "hashes": hashes, "schema": schema, "corners": corners,
        "image": image, "columns": columns, "rows": rows, "square": square,
        "local_mm": local_mm, "preview_size": preview_size,
        "column_step_px": np.linalg.norm(along_columns, axis=2),
        "row_step_px": np.linalg.norm(along_rows, axis=2),
    }


def detect_check(data: dict) -> dict:
    gray = cv2.cvtColor(data["image"], cv2.COLOR_BGR2GRAY)
    pattern = (data["columns"], data["rows"])
    # 原图重新检测，仅用于检查 NPZ 与原图的对应关系，不替换原始角点。
    ok, detected = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    method = "findChessboardCornersSB"
    if not ok:
        ok, detected = cv2.findChessboardCorners(
            gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        method = "findChessboardCorners + cornerSubPix"
        if ok:
            detected = cv2.cornerSubPix(gray, detected, (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
    if not ok:
        return {"detected": False, "note": "重新检测失败；不能据此确认角点与原图对应，停止底座矩阵拟合。"}
    grid = detected.reshape(data["rows"], data["columns"], 2)
    options = []
    for flip_rows in (False, True):
        for flip_columns in (False, True):
            candidate = grid[::-1] if flip_rows else grid
            if flip_columns:
                candidate = candidate[:, ::-1]
            summary = residual_summary(candidate.reshape(-1, 2), data["corners"])
            options.append({"flip_rows": flip_rows, "flip_columns": flip_columns, **summary})
    best = min(options, key=lambda option: option["rms"])
    # 数据对应性检查阈值，绝非机械臂精度阈值。
    return {"detected": True, "method": method, "best_order_alignment": best,
            "unit": "pixel", "correspondence_check_passed": best["max"] <= 3.0,
            "correspondence_limit_px": 3.0,
            "note": "消除棋盘对称翻转后比较；这是两次角点估计的差异，不是真实定位误差。"}


def reuse_inspection(data: dict, config: dict) -> dict:
    """复用第一步的对应性证据；本阶段不调用任何棋盘检测。"""
    value = config.get("verified_inspection_report")
    if not value:
        raise ValueError("缺少第一步检查报告路径；本阶段不会自动重新检测。")
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    previous = read_json(path)
    if previous.get("input_files_unchanged") is not True:
        raise ValueError("第一步报告未确认输入文件未变。")
    for field, actual in (("source_npz", data["npz"]), ("source_raw_image", data["raw"])):
        if Path(previous[field]).resolve() != actual.resolve():
            raise ValueError(f"第一步报告的 {field} 与本次输入不一致。")
        before = previous.get("input_sha256_before_processing", {}).get(str(actual))
        after = previous.get("input_sha256_after_processing", {}).get(str(actual))
        if before != data["hashes"][str(actual)] or after != before:
            raise ValueError(f"输入文件与第一步校验值不一致：{actual}；停止，不自动重检。")
    if previous.get("corner_count") != len(data["corners"]):
        raise ValueError("角点数量与第一步报告不一致。")
    historical = previous["checks"]["raw_image_redetection"]
    if historical.get("correspondence_check_passed") is not True:
        raise ValueError("第一步原图对应性检查未通过。")
    return {**historical, "performed_this_run": False,
            "evidence_source": "previous_inspection_with_matching_sha256",
            "previous_inspection_report": str(path.resolve()),
            "previous_inspection_report_sha256": sha256(path),
            "note": "复用第一步记录，仅验证原始文件 SHA-256 与字段；本次未重新检测或更新角点。"}


def homography(uv: np.ndarray, xy: np.ndarray) -> np.ndarray:
    H, _ = cv2.findHomography(np.asarray(uv, dtype=np.float64),
                              np.asarray(xy, dtype=np.float64), method=0)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        raise ValueError("单应矩阵拟合失败或退化。")
    if abs(H[2, 2]) < 1e-12:
        raise ValueError("单应矩阵不能按 h33=1 归一化。")
    return H / H[2, 2]


def point(p: np.ndarray) -> tuple[int, int]:
    return tuple(np.rint(p).astype(int))


def label(image: np.ndarray, text: str, uv, color=(255, 255, 255), scale=0.5, background=True) -> None:
    uv = point(np.asarray(uv))
    if background:
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(image, (uv[0] - 3, uv[1] - height - 3),
                      (uv[0] + width + 3, uv[1] + baseline + 2), (24, 24, 24), -1)
    cv2.putText(image, text, uv, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate(data: dict, H_local: np.ndarray, robot_H: np.ndarray | None = None,
             robot_center=None) -> np.ndarray:
    img = data["image"].copy()
    corners, local = data["corners"], data["local_mm"]
    columns, rows = data["columns"], data["rows"]
    # 添加底部说明区，不裁切也不缩放原图；像素坐标原点仍为原始左上角。
    img = cv2.copyMakeBorder(img, 0, 190 if robot_H is not None else 140, 0, 0,
                             cv2.BORDER_CONSTANT, value=(24, 24, 24))
    for r in range(rows):
        poly = np.rint(corners[r * columns:(r + 1) * columns]).astype(np.int32)
        cv2.polylines(img, [poly], False, (110, 170, 110), 1, cv2.LINE_AA)
    for index, uv in enumerate(corners):
        cv2.circle(img, point(uv), 3, (0, 230, 255), -1, cv2.LINE_AA)
        label(img, str(index), uv + [4, -4], scale=0.32, background=False)
    center_px = (project(np.linalg.inv(robot_H), np.array([robot_center], dtype=float))[0]
                 if robot_H is not None else project(np.linalg.inv(H_local), np.array([[0.0, 0.0]]))[0])
    cv2.drawMarker(img, point(center_px), (255, 255, 0), cv2.MARKER_CROSS, 24, 2)
    center_text = (f"Pattern center ({robot_center[0]:g}, {robot_center[1]:g}) mm"
                   if robot_H is not None else "Pattern center")
    center_label = np.array([820, 465]) if robot_H is not None else center_px + [17, 0]
    if robot_H is not None:
        cv2.line(img, point(center_px + [12, 4]), point(center_label + [-8, -4]), (180, 180, 180), 1, cv2.LINE_AA)
    label(img, center_text, center_label, (255, 255, 0), scale=0.48)
    col_end, row_end = columns - 1, (rows - 1) * columns
    a_color, b_color = (0, 120, 255), (255, 200, 0)
    cv2.arrowedLine(img, point(corners[0]), point(corners[col_end]), a_color, 3, cv2.LINE_AA, tipLength=0.08)
    cv2.arrowedLine(img, point(corners[0]), point(corners[row_end]), b_color, 3, cv2.LINE_AA, tipLength=0.06)
    axis_a = ("+X" if data.get("robot_x_sign", 1) > 0 else "-X")
    axis_b = ("+Y" if data.get("robot_y_sign", -1) > 0 else "-Y")
    a_text = f"A: 0 -> {col_end}" + (f" = {axis_a}" if robot_H is not None else "")
    label(img, a_text, (corners[0] + corners[col_end]) / 2 + [-75, -25], a_color, 0.6)
    b_label = (corners[0] + corners[row_end]) / 2 + [-175, 0]
    cv2.rectangle(img, point(b_label + [-18 if robot_H is not None else -8, -28]),
                  point(b_label + [170, 8]), (24, 24, 24), -1)
    b_text = f"B: 0 -> {row_end}" + (f" = {axis_b}" if robot_H is not None else "")
    label(img, b_text, b_label + [-10 if robot_H is not None else 0, 0], b_color, 0.55 if robot_H is not None else 0.7)
    if robot_H is not None:
        center = np.asarray(robot_center, dtype=float)
        for delta, axis_text, color in (([40, 0], "+X", a_color), ([0, 40], "+Y", b_color)):
            end = project(np.linalg.inv(robot_H), np.array([center + delta]))[0]
            cv2.arrowedLine(img, point(center_px), point(end), color, 2, cv2.LINE_AA, tipLength=0.1)
            label(img, axis_text, end + ([32, 10] if axis_text == "+X" else [8, -8]), color, scale=0.6)
    special_ids = [0, col_end, row_end, len(corners) - 1]
    predictions = project(robot_H, corners) if robot_H is not None else local
    for index in special_ids:
        offset = [-160, -15] if index % columns == 0 else [14, 8]
        x, y = predictions[index]
        prefix = "Robot" if robot_H is not None else "Local"
        label(img, f"P{index} {prefix} ({x:.1f}, {y:.1f}) mm", corners[index] + offset, scale=0.4)
    h = data["image"].shape[0]
    label(img, "A follows saved columns (0 -> 6); B follows saved rows (0 -> 63).", [24, h + 28], scale=0.6)
    if robot_H is None:
        label(img, "Robot +/- directions UNKNOWN. Local coordinates only; no robot XY matrix released.", [24, h + 60], (0, 210, 255), 0.55)
    else:
        label(img, f"A = {axis_a}, B = {axis_b}. Centered arrows show robot +X and +Y. All XY values are in mm.",
              [24, h + 60], (0, 210, 255), 0.55)
    label(img, "15 mm square size and (160,0) center are supplied values; physical validation is pending.", [24, h + 92], scale=0.52)
    label(img, "No robot control. Fit residual is not independently measured positioning accuracy.", [24, h + 122], scale=0.55)
    if robot_H is not None:
        residual = residual_summary(project(robot_H, corners), data["robot_points"])
        label(img, f"70-point fit residual: RMS {residual['rms']:.4f} mm; maximum {residual['max']:.4f} mm.",
              [24, h + 151], (120, 230, 160), 0.55)
        label(img, "Existing 70 corners reused; NO chessboard detection performed in this fitting run.",
              [24, h + 179], scale=0.55)
    return img


def new_output(source: Path) -> Path:
    base = ROOT / "outputs"
    base.mkdir(exist_ok=True)
    if base.resolve().is_relative_to(source):
        raise ValueError("输出目录不能位于原始数据目录内。")
    stamp = datetime.now(SHANGHAI).strftime("%Y%m%d_%H%M%S_%f")
    out = base / stamp
    out.mkdir(exist_ok=False)
    return out


def assert_unchanged(data: dict) -> None:
    for path in data["paths"]:
        if sha256(path) != data["hashes"][str(path)]:
            raise RuntimeError(f"输入文件在处理期间发生变化：{path}")


def inspect(config: dict, *, fit_robot: bool = False) -> Path:
    data = load_data(config)
    # 本地网格的两个正方向仅为数组列/行递增方向，不带机械臂方向含义。
    H_local = homography(data["corners"], data["local_mm"])
    local_fit = residual_summary(project(H_local, data["corners"]), data["local_mm"])
    inverse_fit = residual_summary(project(np.linalg.inv(H_local), data["local_mm"]), data["corners"])
    redetection = reuse_inspection(data, config) if fit_robot else {**detect_check(data), "performed_this_run": True}
    robot_H, robot_points = None, None
    if fit_robot:
        confirmation = config["direction_confirmation"]
        if confirmation.get("confirmed_by_user") is not True:
            raise ValueError("机械臂正方向未经用户确认；请先运行 inspect 并确认 A、B 箭头。")
        sx = confirmation.get("columns_0_to_6_robot_x_sign")
        sy = confirmation.get("rows_0_to_63_robot_y_sign")
        if type(sx) is not int or sx not in (-1, 1) or type(sy) is not int or sy not in (-1, 1):
            raise ValueError("两个方向必须由用户明确确认为整数 +1 或 -1。")
        if not str(confirmation.get("evidence") or "").strip():
            raise ValueError("缺少用户方向确认的文字证据。")
        if config.get("board_columns_parallel_to_robot_axis") != "X":
            raise ValueError("当前程序只支持已知棋盘横边平行机械臂 X 的情况。")
        if not redetection.get("correspondence_check_passed", False):
            raise ValueError("原图对应性检查未通过；不能输出底座坐标矩阵。")
        center = np.asarray(config["board_pattern_center_robot_mm"], dtype=np.float64)
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError("棋盘图案中心必须为两个有限的毫米坐标。")
        robot_points = data["local_mm"] * [sx, sy] + center
        robot_H = homography(data["corners"], robot_points)
        data["robot_points"] = robot_points
        data["robot_x_sign"], data["robot_y_sign"] = sx, sy
        predicted = project(robot_H, data["corners"])
        robot_fit = residual_summary(predicted, robot_points)
        inverse_fit = residual_summary(project(np.linalg.inv(robot_H), robot_points), data["corners"])
        grid_prediction = predicted.reshape(data["rows"], data["columns"], 2)
        column_dx = np.diff(grid_prediction[..., 0], axis=1)
        row_dy = np.diff(grid_prediction[..., 1], axis=0)
        if not ((column_dx * sx > 0).all() and (row_dy * sy > 0).all()):
            raise ValueError("预测行列方向与用户指定 X/Y 正负方向冲突；停止输出矩阵。")
        # 往返验证只能确认矩阵方向/实现，不是独立精度验证。
        roundtrip = project(np.linalg.inv(robot_H), predicted)
        roundtrip_error = float(np.max(np.linalg.norm(roundtrip - data["corners"], axis=1)))
        if roundtrip_error > 1e-6:
            raise ValueError("像素→底座→像素的矩阵往返检查失败。")
    out = new_output(data["source"])
    columns, rows, square = data["columns"], data["rows"], data["square"]
    key_ids = [0, columns - 1, (rows - 1) * columns, columns * rows - 1]
    correspondence_ok = redetection.get("correspondence_check_passed", False)
    status = ("robot_plane_fitted_pending_physical_validation" if fit_robot
              else "inspection_complete_direction_confirmation_required" if correspondence_ok
              else "inspection_requires_source_correspondence_review")
    report = {
        "status": status,
        "created_at": datetime.now(SHANGHAI).isoformat(),
        "source_npz": str(data["npz"]), "source_raw_image": str(data["raw"]),
        "source_preview_image": str(data["preview"]) if data["preview"].is_file() else None,
        "input_sha256_before_processing": data["hashes"],
        "npz_fields": data["schema"],
        "image_size_px": [int(data["image"].shape[1]), int(data["image"].shape[0])],
        "inner_corners_columns_rows": [columns, rows], "corner_count": len(data["corners"]),
        "checks": {"finite_unique_in_bounds": True, "grid_order_consistent": True,
                   "metadata_matches_user_specification": True, "raw_image_redetection": redetection},
        "chessboard_detection_performed_this_run": not fit_robot,
        "nominal_geometry": {"square_size_mm": square, "pattern_extent_mm": [(columns + 1) * square, (rows + 1) * square],
                             "inner_corner_span_mm": [(columns - 1) * square, (rows - 1) * square],
                             "pattern_center_robot_mm": config["board_pattern_center_robot_mm"],
                             "physical_dimensions_independently_measured": False},
        "grid_spacing_px": {
            "columns_min_median_max": [float(f(data["column_step_px"])) for f in (np.min, np.median, np.max)],
            "rows_min_median_max": [float(f(data["row_step_px"])) for f in (np.min, np.median, np.max)]},
        "corner_reference_pixels": {str(i): data["corners"][i].tolist() for i in key_ids},
        "local_fit_residual_mm_not_positioning_accuracy": local_fit,
        "inverse_fit_residual_px_not_positioning_accuracy": inverse_fit,
        "direction_confirmation": config["direction_confirmation"],
        "independent_robot_positioning_error_mm": None,
        "accuracy_requirement_passed": None,
        "camera_distortion": "没有相机内参/畸变参数，本阶段处理原始像素；单张平面单应性不能独立识别镜头畸变。",
        "robot_commands_sent": False,
    }
    if fit_robot:
        center_uv = project(np.linalg.inv(robot_H), np.array([center]))[0]
        checked_center = project(robot_H, np.array([center_uv]))[0]
        sample_ids = [0, columns - 1, (rows // 2 - 1) * columns + columns // 2,
                      (rows // 2) * columns + columns // 2, (rows - 1) * columns, columns * rows - 1]
        samples = [{"id": i, "pixel_uv": data["corners"][i].tolist(),
                    "theoretical_robot_xy_mm": robot_points[i].tolist(), "predicted_robot_xy_mm": predicted[i].tolist(),
                    "fit_residual_mm": float(np.linalg.norm(predicted[i] - robot_points[i]))} for i in sample_ids]
        report["robot_fit_residual_mm_not_positioning_accuracy"] = robot_fit
        report["sample_corner_predictions"] = samples
        report["matrix_direction_checks"] = {
            "matrix_maps": "raw_pixel_uv_to_robot_base_XY_mm", "robot_axes_not_swapped": True,
            "all_column_steps_follow_confirmed_X_sign": True, "all_row_steps_follow_confirmed_Y_sign": True,
            "A_0_to_6_predicted_delta_mm": (predicted[columns - 1] - predicted[0]).tolist(),
            "B_0_to_63_predicted_delta_mm": (predicted[(rows - 1) * columns] - predicted[0]).tolist(),
            "pattern_center_pixel_uv_from_model": center_uv.tolist(),
            "pattern_center_predicted_robot_xy_mm": checked_center.tolist(),
            "center_is_model_derived_not_independent_measurement": True,
            "maximum_pixel_robot_pixel_roundtrip_error_px": roundtrip_error,
            "note": "根据用户确认约定，未发现文件/数学层面的冲突；无独立实物轴向测量证据。"}
    with (out / "corners_local_mm.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "row", "column", "u_px", "v_px", "board_column_mm", "board_row_mm"])
        for i, (uv, xy) in enumerate(zip(data["corners"], data["local_mm"])):
            writer.writerow([i, i // columns, i % columns, *uv.tolist(), *xy.tolist()])
    image_name = "robot_coordinate_verification.png" if fit_robot else "direction_check.png"
    image_write(out / image_name, annotate(data, H_local, robot_H, config["board_pattern_center_robot_mm"]))
    if robot_H is not None:
        matrix = {"pixel_to_robot_xy_homography": robot_H.tolist(), "pixel_convention": "u right, v down, origin at original image upper-left",
                  "robot_xy_to_pixel_homography": np.linalg.inv(robot_H).tolist(),
                  "matrix_direction": "raw_pixel_uv_to_robot_base_XY_mm",
                  "robot_unit": "mm", "image_size_px": report["image_size_px"],
                  "source_sha256": data["hashes"], "direction_confirmation": config["direction_confirmation"],
                  "fit_method": "OpenCV findHomography(method=0); all 70 saved corners; no detection",
                  "fit_residual_mm": robot_fit,
                  "matrix_direction_checks": report["matrix_direction_checks"],
                  "calibration_pixel_convex_hull": cv2.convexHull(data["corners"].astype(np.float32)).reshape(-1, 2).tolist(),
                  "distortion_correction_applied": False,
                  "independent_physical_direction_verified": False,
                  "verified_prior_inspection": redetection,
                  "independent_positioning_error_mm": None,
                  "validity": "同一固定相机、原始1280x720像素、相同标定平面；棋盘外属于外推且未经独立验证。"}
        write_json(out / "pixel_to_robot_xy.json", matrix)
        np.savez(out / "pixel_to_robot_xy.npz", H_pixel_to_robot_mm=robot_H,
                 H_robot_mm_to_pixel=np.linalg.inv(robot_H), image_size_px=report["image_size_px"])
        formula = ("像素 u 向右，v 向下；机械臂 X、Y 单位 mm。\n\n"
                   "H =\n" + np.array2string(robot_H, precision=12) + "\n\n"
                   f"d = ({robot_H[2,0]:.12g})*u + ({robot_H[2,1]:.12g})*v + ({robot_H[2,2]:.12g})\n"
                   f"X = (({robot_H[0,0]:.12g})*u + ({robot_H[0,1]:.12g})*v + ({robot_H[0,2]:.12g}))/d\n"
                   f"Y = (({robot_H[1,0]:.12g})*u + ({robot_H[1,1]:.12g})*v + ({robot_H[1,2]:.12g}))/d\n\n"
                   "70 个拟合点的残差不是独立定位误差。尺寸与底座参考点尚需实测。\n")
        (out / "转换公式.txt").write_text(formula, encoding="utf-8")
        with (out / "robot_corner_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "u_px", "v_px", "nominal_X_mm", "nominal_Y_mm", "predicted_X_mm", "predicted_Y_mm", "fit_residual_mm"])
            predicted = project(robot_H, data["corners"])
            for i, (uv, expected, actual) in enumerate(zip(data["corners"], robot_points, predicted)):
                writer.writerow([i, *uv, *expected, *actual, float(np.linalg.norm(actual - expected))])
    # 对输入再计算 SHA-256：本程序绝不写入源目录。
    assert_unchanged(data)
    report["input_sha256_after_processing"] = {str(p): sha256(p) for p in data["paths"]}
    report["input_files_unchanged"] = True
    write_json(out / "inspection.json", report)
    (out / "config_snapshot.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checks = redetection.get("best_order_alignment")
    match_text = (("第一步已检测到角点，对应性检查" + ("通过" if correspondence_ok else "未通过")
                   + f"，消除对称顺序差异后 RMS={checks['rms']:.4f} px，最大={checks['max']:.4f} px。")
                  if checks else "检测失败，需人工检查，暂不能确认对应关系。")
    direction_text = (f"已按用户确认生成底座 XY 矩阵，方向证据：{config['direction_confirmation']['evidence']}"
                      if fit_robot else "尚未确认机械臂正方向，未生成底座 XY 矩阵，也未代填方向。")
    next_step_text = ("采用未参与拟合的平面点，测量其底座 XY，与预测值比较并记录独立误差。" if fit_robot
                      else "确认 A/B 与机械臂的正方向后，再生成底座转换矩阵、数值公式及底座预测坐标验证图。" if correspondence_ok
                      else "首先核对原始图片和角点文件的对应关系；对应性检查通过后，再确认 A/B 正方向并拟合底座矩阵。")
    detection_text = (f"本次没有重新检测角点。读取第一步报告 `{redetection['previous_inspection_report']}`，\n"
                      f"通过 NPZ/原图的 SHA-256 确认是已检查的同一份输入。{match_text}"
                      if fit_robot else f"从原图重新检测：{match_text}")
    confirmation_text = ((f"本轮已明确确认 A={'+' if sx > 0 else '−'}X、B={'+' if sy > 0 else '−'}Y；在现有记录中没有发现已确认的相反约定。"
                         "这不是独立实物轴向测量，程序不会根据图像猜测设备轴方向。" if fit_robot
                         else "请用户确认 A 对应机械臂 +X 还是 −X、B 对应 +Y 还是 −Y；相机画面方向本身不能确定机械臂正方向。"))
    coordinate_legend = ("图中 Robot 均为底座坐标预测值，中心处显示底座 +X、+Y 方向；原图区域未缩放，底部为新增说明区。"
                         if fit_robot else "图中 Local 仅为局部网格坐标；原图区域未缩放，底部为新增说明区。")
    fit_metric = robot_fit if fit_robot else local_fit
    fit_description = "底座平面单应性" if fit_robot else "局部平面单应性（仅作几何检查）"
    fit_section = ""
    if fit_robot:
        sample_table = "\n".join(
            f"|{s['id']}|({s['pixel_uv'][0]:.3f}, {s['pixel_uv'][1]:.3f})|"
            f"({s['theoretical_robot_xy_mm'][0]:.3f}, {s['theoretical_robot_xy_mm'][1]:.3f})|"
            f"({s['predicted_robot_xy_mm'][0]:.3f}, {s['predicted_robot_xy_mm'][1]:.3f})|{s['fit_residual_mm']:.4f}|" for s in samples)
        fit_section = f"""## 正式底座矩阵与理论角点核对

本轮确认的角点公式：**X={center[0]:g}+({sx})×(c−3)×15；Y={center[1]:g}+({sy})×(r−4.5)×15**。单位均为 mm。
矩阵方向严格为 **原始像素 (u,v) → 底座 (X,Y) mm**；反向矩阵另存为明确命名的字段。

```text
H =
{np.array2string(robot_H, precision=12)}

d = h31*u + h32*v + h33
X = (h11*u + h12*v + h13) / d
Y = (h21*u + h22*v + h23) / d
```

完整数值公式见同目录 `转换公式.txt`，70 点预测见 `robot_corner_predictions.csv`。

|角点编号|原始像素 (u,v)|理论 (X,Y) mm|预测 (X,Y) mm|拟合残差 mm|
|---|---|---|---|---|
{sample_table}

底座坐标拟合残差：RMS **{robot_fit['rms']:.6f} mm**，最大 **{robot_fit['max']:.6f} mm**。
预测所有相邻列均沿 {'+X' if sx > 0 else '−X'}、所有相邻行均沿 {'+Y' if sy > 0 else '−Y'}；未发生 X/Y 交换。
A(0→6)预测增量为 {report['matrix_direction_checks']['A_0_to_6_predicted_delta_mm']} mm，
B(0→63)为 {report['matrix_direction_checks']['B_0_to_63_predicted_delta_mm']} mm。
模型图案中心像素为 ({center_uv[0]:.6f}, {center_uv[1]:.6f})，映射到 ({checked_center[0]:.6f}, {checked_center[1]:.6f}) mm；
该像素由模型反算，不是额外测得的验证点。往返最大误差 {roundtrip_error:.3g} px 只证明矩阵方向/实现一致。

"""
    markdown = f"""# 众灵 J1 USB 相机平面标定：{'拟合结果' if fit_robot else '第一步数据检查'}

- 真实输入 NPZ：`{data['npz']}`
- 对应原图：`{data['raw']}`
- 图片尺寸：{report['image_size_px'][0]} × {report['image_size_px'][1]} px。
- 角点：{columns} 列 × {rows} 行，共 {len(data['corners'])} 个；坐标有限、无重复、在图像内，网格顺序连续。
- NPZ 中的角点数、15 mm 格长及分辨率与当前用户规格一致。
- {detection_text}历史重检差异只检查数据对应关系，不等于真实定位误差。
- 已核对处理前后的输入 SHA-256，原始文件未改变。预览图不用于拟合。

## 几何与坐标约定

标称格长 {square:g} mm；8 × 11 格的图案外框为 **120 × 165 mm**，内角点覆盖 **90 × 135 mm**。
保留 NPZ 保存顺序，第 i 个点的列号 c=i%7、行号 r=i//7。图案中心处于第 4 列与中间两行之间。
局部坐标 a=(c−3)×15，b=(r−4.5)×15，范围分别为 [−45,45]、[−67.5,67.5] mm。
局部 a、b 仅表示列/行递增方向，不能自行解释为机械臂 +X、+Y。

用户给定图案中心为底座 (160,0) mm，横边平行 X。
名义底座角点为 **X=160+sX×a，Y=sY×b**，sX、sY 以配置中用户明确确认的方向为准。
图案外框、格长和底座中心均为给定值，尚无独立物理量测证明打印尺寸/摆放准确。

## 方向检查

{direction_text}

检查图中 **A 为角点 0→6**（图像大致向右），**B 为角点 0→63**（图像大致向下）。
{confirmation_text}
{coordinate_legend}

![检查图]({(out / image_name).as_posix()})

{fit_section}
## 数据一致性与误差

使用全部 70 个保存角点拟合{fit_description}：
点的毫米坐标残差 RMS **{fit_metric['rms']:.6f} mm**、最大 **{fit_metric['max']:.6f} mm**；
逆映射像素残差 RMS **{inverse_fit['rms']:.6f} px**、最大 **{inverse_fit['max']:.6f} px**。
这些是同一批拟合点的残差，不能表示机械臂真实定位精度，不能证明真实 15 mm 格长或中心摆放准确。
当前没有独立测试点的机械臂底座实测坐标，没有真实定位误差，也没有精度达标结论。

没有相机内参与畸变参数，本阶段处理原始像素。单应性适用于固定相机与同一平面；
不能由一张平面图独立校准镜头畸变，也不能直接保证离开该平面的物体坐标准确。

## 下一步

{next_step_text}
同时人工量测多个连续格子的总长（横向 8 格应为 120 mm、纵向 11 格应为 165 mm），
并核实图案中心相对于底座的 (160,0) mm 位置。之后采用未参与拟合的平面点做独立误差验证。
本程序没有串口、USB 设备控制、网络控制或舵机指令接口；本阶段没有控制机械臂。

运行环境：Python {platform.python_version()}，NumPy {np.__version__}，OpenCV {cv2.__version__}。
"""
    (out / "数据检查报告.md").write_text(markdown, encoding="utf-8")
    if fit_robot:
        # 稳定入口仅指向已成功写完、输入校验通过的结果；每次完整结果仍单独留档。
        write_json(ROOT / "calibration_result.json", {
            "matrix_file": (out / "pixel_to_robot_xy.json").relative_to(ROOT).as_posix(),
            "matrix_sha256": sha256(out / "pixel_to_robot_xy.json"),
            "report_file": (out / "数据检查报告.md").relative_to(ROOT).as_posix(),
            "visualization_file": (out / image_name).relative_to(ROOT).as_posix(),
            "corner_predictions_file": (out / "robot_corner_predictions.csv").relative_to(ROOT).as_posix(),
            "robot_commands_sent": False})
    print(json.dumps({"status": report["status"], "output_directory": str(out),
                      "corner_count": report["corner_count"], "image_size_px": report["image_size_px"],
                      "raw_image_redetection": redetection, "source_files_unchanged": True,
                      "robot_matrix_written": robot_H is not None}, ensure_ascii=False, indent=2))
    return out


def predict(args) -> None:
    from pixel_to_robot import PlanarCalibration
    model = PlanarCalibration.from_file(args.matrix)
    x, y = model.pixel_to_robot(args.u, args.v)
    print(json.dumps({"u_px": args.u, "v_px": args.v, "X_mm": x, "Y_mm": y,
                      "within_calibration_corner_hull": model.within_calibration_hull(args.u, args.v),
                      "note": "仅适用于同一固定相机和标定平面；预测值未经独立定位验证。"}, ensure_ascii=False, indent=2))


def main() -> int:
    # 避免 Windows 本地编码导致中文 JSON 在日志中乱码。
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "calibration_config.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="只做数据检查、局部几何检查与方向标记，不输出底座矩阵")
    sub.add_parser("fit", help="仅在用户确认方向后，生成像素到底座 XY 的单应矩阵")
    prediction = sub.add_parser("predict", help="用已确认矩阵计算给定像素的底座 XY，不操作机械臂")
    prediction.add_argument("--matrix", type=Path, required=True)
    prediction.add_argument("--u", type=float, required=True)
    prediction.add_argument("--v", type=float, required=True)
    args = parser.parse_args()
    try:
        if args.command == "predict":
            predict(args)
        else:
            inspect(read_json(args.config), fit_robot=args.command == "fit")
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as exc:
        print(json.dumps({"status": "stopped", "reason": str(exc), "robot_commands_sent": False}, ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
