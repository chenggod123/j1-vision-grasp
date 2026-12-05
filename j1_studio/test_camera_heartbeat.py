# -*- coding: utf-8 -*-
"""Offline camera-heartbeat tests. No camera, COM port, or ESP32 access."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import j1_loop_fixed_target as controller  # noqa: E402


class FakeCameraStream:
    def __init__(self):
        self.packets = []

    def publish(self, frame, detail=""):
        self.packets.append((frame, detail))


def test_capture_heartbeat_is_independent_of_vision():
    now = time.monotonic()
    shared = {
        "frame_at": now,       # deliberately fresh processed-frame timestamp
        "camera_at": 0.0,
        "vision_at": 0.0,
        "target_at": 0.0,
        "xy": None,
        "camera_error": None,
        "camera_error_at": 0.0,
    }
    lock = threading.Lock()
    stream = FakeCameraStream()

    controller.install_camera_heartbeat(stream, shared, lock)
    stream.publish(object())
    controller.require_fresh_camera_frame(
        shared, lock, stage="unit-test", timeout=2.0
    )

    with lock:
        assert shared["camera_at"] > 0.0
        assert shared["camera_error"] is None
        assert shared["vision_at"] == 0.0
        successful_frame_at = shared["camera_at"]

    stream.publish(None, "simulated read failure")
    with lock:
        assert shared["camera_at"] == successful_frame_at
        assert shared["camera_error"] == "simulated read failure"

    # A recent processed-frame timestamp must not mask a stale capture thread.
    with lock:
        shared["camera_at"] = time.monotonic() - 3.0
        shared["frame_at"] = time.monotonic()
    try:
        controller.require_fresh_camera_frame(
            shared, lock, stage="stale-camera-test", timeout=2.0
        )
    except RuntimeError as exc:
        assert "相机采集线程" in str(exc)
    else:
        raise AssertionError("stale capture heartbeat must fail closed")


if __name__ == "__main__":
    test_capture_heartbeat_is_independent_of_vision()
    print("[PASS] capture-thread heartbeat is independent of vision processing")
    print("[PASS] failed camera reads do not refresh the successful-frame heartbeat")
    print("[PASS] fresh vision timestamp cannot mask a stale camera capture thread")
