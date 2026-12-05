J1 Robot Studio R5.2 — stable live sync patch

Install into the existing project, not a new Python environment.
This patch changes only j1_studio files. It does not replace the original controller, camera, IK, detector, serial modules, calibration, CAD meshes or logs.

1. Close the old controller and CAD UI. Verify the physical arm has stopped and safely recover the original neutral posture using the established manufacturer procedure. Do not automatically send a return-home command after an interrupted cycle.
2. Use the original .venv to run j1_studio/test_live_bridge.py. No hardware access.
3. Use run_live.py --dry-run --x 161.38 --y 2.79 for baseline and run_live.py --pitch -62 --dry-run --x 172.28 --y 57.96 for experimental pitch. No hardware access.
4. Run studio.py --live in the existing UI environment. Confirm live mode is ready. Then run run_live.py --pitch -62 --execute --max-cycles 1 using the original .venv. Only the original controller may own COM3. The YES confirmation stays in place.
5. To return to the original pitch, omit --pitch. The original source files are unchanged. To use the original controller independently, close the UI and run j1_loop_fixed_target.py.

Changes: UI no longer opens active cycle JSON files; the optional old task_log helper is an inert compatibility shim. UDP v2 retains the full target and planning payload. UI shows target information before updating pose graphics. The controller retries the original atomic log write for permission/sharing failures with up to 0.71 seconds of cumulative backoff. A sustained failure still propagates and stops the controller; no safety checks are bypassed. No retry of motor commands. No extra serial queries. The UI never issues motion commands.

Validated: Python compilation, localhost UDP, recorded/synthetic command and target progression, temporary and persistent write failures using injected exceptions, offline baseline and -62 planner on retrieved project source. Actual Windows sharing and rendering behavior and -62 physical grasp remain unverified. The -62 option is an explicit single-run test, not an adaptive angle algorithm or physical collision certification. Quit the original controller with Q; closing the UI does not stop the motor.
