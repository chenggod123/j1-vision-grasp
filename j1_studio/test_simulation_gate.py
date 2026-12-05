# -*- coding: utf-8 -*-
"""Offline protocol tests. No camera, COM port, or ESP32 access."""
import json
import tempfile
import threading
import time
from pathlib import Path

import simulation_gate as gate


def sample_payload():
    home = {str(i): 1500 for i in range(6)}
    pose = {str(i): 1500 for i in range(6)}
    high = {
        "start_prad": home,
        "target_xy_mm": [169.22, 0.95],
        "commands": [{"phase": "HIGH_APPROACH", "pose": pose, "duration_ms": 120}],
        "end_pose_pwm": pose,
    }
    plan = {
        "xy_pick_mm": [169.22, 0.95],
        "start_prad_us": pose,
        "end_high_pose_us": pose,
        "home_pose_reference_us": home,
        "segments": {
            "DESCEND_TO_70": [{"pose": pose, "duration_ms": 120}],
            "RETURN_HOME": [{"pose": home, "duration_ms": 120}],
        },
    }
    checks = {"all_pwm_within_650_2350": True, "pass": True}
    return high, plan, checks


def test_digest_and_restore():
    high, plan, checks = sample_payload()
    response = {
        "schema": 1, "status": "PASS", "high_plan": high, "plan": plan,
        "checks": checks,
        "plan_sha256": gate.plan_digest(high, plan, checks),
    }
    restored_high, restored_plan = gate._validate_returned_plan(
        response, [169.22, 0.95], {i: 1500 for i in range(6)}
    )
    assert restored_high["start_prad"] == {i: 1500 for i in range(6)}
    assert restored_plan["segments"]["RETURN_HOME"][-1]["pose"] == {i: 1500 for i in range(6)}

    bad = dict(response)
    bad["plan_sha256"] = "0" * 64
    try:
        gate._validate_returned_plan(bad, [169.22, 0.95], {i: 1500 for i in range(6)})
    except RuntimeError as exc:
        assert "SHA256" in str(exc)
    else:
        raise AssertionError("bad digest must be rejected")


def test_file_handshake():
    with tempfile.TemporaryDirectory() as folder:
        gate.RUNTIME = Path(folder)
        result = {}
        error = {}

        def controller():
            try:
                shared = {"frame_at": 0.0, "camera_at": time.monotonic(), "camera_error": None}
                result.update(gate.wait_for_simulation_plan(
                    [169.22, 0.95], {i: 1500 for i in range(6)},
                    threading.Event(), shared, threading.Lock(), timeout=3.0
                ))
            except Exception as exc:
                error["value"] = exc

        thread = threading.Thread(target=controller)
        thread.start()
        deadline = time.monotonic() + 1.0
        request_path = None
        while time.monotonic() < deadline:
            paths = list(Path(folder).glob("*.request.json"))
            if paths:
                request_path = paths[0]
                break
            time.sleep(0.01)
        assert request_path is not None, "controller did not publish request"
        request = json.loads(request_path.read_text(encoding="utf-8"))
        high, plan, checks = sample_payload()
        response = {
            "schema": 1, "request_id": request["request_id"], "status": "PASS",
            "high_plan": high, "plan": plan, "checks": checks,
            "plan_sha256": gate.plan_digest(high, plan, checks),
            "simulation_scope": "offline protocol test",
        }
        gate.write_json_atomic(
            Path(folder) / f"{request['request_id']}.response.json", response
        )
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert not error, error
        assert result["plan"]["xy_pick_mm"] == [169.22, 0.95]
        assert result["request_id"] == request["request_id"]


if __name__ == "__main__":
    test_digest_and_restore()
    test_file_handshake()
    print("[PASS] simulation gate digest / fail-closed handshake / pose restoration")
