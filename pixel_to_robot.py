"""加载已保存的单应矩阵，将原始 1280×720 像素转换为底座毫米坐标。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


class PlanarCalibration:
    """纯坐标换算类；不获取相机图像、不检测棋盘、不连接机械臂。"""

    def __init__(self, metadata: dict):
        if metadata.get("matrix_direction") != "raw_pixel_uv_to_robot_base_XY_mm":
            raise ValueError("矩阵方向标记错误；需要原始像素 UV 到底座 XY 的矩阵。")
        if metadata.get("robot_unit") != "mm":
            raise ValueError("矩阵坐标单位必须为毫米。")
        self.metadata = metadata
        self.H = np.asarray(metadata["pixel_to_robot_xy_homography"], dtype=np.float64)
        if self.H.shape != (3, 3) or not np.isfinite(self.H).all() or np.linalg.matrix_rank(self.H) < 3:
            raise ValueError("单应矩阵必须为有限且满秩的 3×3 矩阵。")
        self.H_inverse = np.linalg.inv(self.H)
        self.width, self.height = map(int, metadata["image_size_px"])
        self.hull = np.asarray(metadata["calibration_pixel_convex_hull"], dtype=np.float64)
        if self.width <= 0 or self.height <= 0 or self.hull.ndim != 2 or self.hull.shape[1] != 2 or len(self.hull) < 3:
            raise ValueError("缺少有效的标定分辨率或角点凸包。")

    @classmethod
    def from_file(cls, matrix_path: str | Path | None = None) -> "PlanarCalibration":
        if matrix_path is None:
            manifest = json.loads((ROOT / "calibration_result.json").read_text(encoding="utf-8"))
            matrix_path = ROOT / manifest["matrix_file"]
            payload = matrix_path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != manifest["matrix_sha256"]:
                raise ValueError("正式矩阵的校验值与结果入口不一致。")
        else:
            payload = Path(matrix_path).read_bytes()
        return cls(json.loads(payload.decode("utf-8")))

    @staticmethod
    def _transform(H: np.ndarray, points) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError("输入必须为有限的 N×2 坐标数组。")
        q = np.column_stack((points, np.ones(len(points)))) @ H.T
        if (np.abs(q[:, 2]) < 1e-12).any():
            raise ValueError("变换分母接近零。")
        result = q[:, :2] / q[:, 2:3]
        if not np.isfinite(result).all():
            raise ValueError("变换结果不是有限坐标。")
        return result

    def pixels_to_robot(self, uv) -> np.ndarray:
        """N×2 原始像素 → N×2 底座毫米坐标；不接受缩放/裁剪后的像素。"""
        points = np.asarray(uv, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError("像素输入必须为有限的 N×2 数组。")
        if not ((points[:, 0] >= 0).all() and (points[:, 0] < self.width).all()
                and (points[:, 1] >= 0).all() and (points[:, 1] < self.height).all()):
            raise ValueError(f"像素必须在原始 {self.width}×{self.height} 图像内。")
        return self._transform(self.H, points)

    def pixel_to_robot(self, u: float, v: float) -> tuple[float, float]:
        xy = self.pixels_to_robot([[u, v]])[0]
        return float(xy[0]), float(xy[1])

    def robot_to_pixels(self, xy) -> np.ndarray:
        """N×2 底座毫米坐标 → N×2 像素；仅供同一平面上的可视化/矩阵核对。"""
        return self._transform(self.H_inverse, xy)

    def within_calibration_hull(self, u: float, v: float) -> bool:
        p = np.asarray([u, v], dtype=np.float64)
        if not np.isfinite(p).all():
            raise ValueError("像素必须为有限值。")
        edges = np.roll(self.hull, -1, axis=0) - self.hull
        delta = p - self.hull
        cross = edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0]
        return bool((cross >= -1e-6).all() or (cross <= 1e-6).all())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("u", type=float, help="原始图像横坐标，向右增加")
    parser.add_argument("v", type=float, help="原始图像纵坐标，向下增加")
    parser.add_argument("--matrix", type=Path, help="指定矩阵 JSON；省略时读取工作区 calibration_result.json")
    args = parser.parse_args()
    try:
        model = PlanarCalibration.from_file(args.matrix)
        x, y = model.pixel_to_robot(args.u, args.v)
        print(json.dumps({"u_px": args.u, "v_px": args.v, "X_mm": x, "Y_mm": y,
                          "within_calibration_corner_hull": model.within_calibration_hull(args.u, args.v),
                          "independent_positioning_error_mm": None,
                          "note": "同一固定相机与标定平面；角点凸包外为外推。真实定位误差尚未独立验证。",
                          "robot_commands_sent": False}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "stopped", "reason": str(exc)}, ensure_ascii=False))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
