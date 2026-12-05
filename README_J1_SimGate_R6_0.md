# J1 Studio R6.0 — Simulation Preflight Gate

## What changed

The motion flow is now:

1. The camera detects and locks a red-block XY target.
2. The controller reads the six current PRAD values. It does not move.
3. The controller writes a unique preflight request for J1 Studio.
4. J1 Studio runs `plan_export.py` to calculate the high approach, IK/PWM trajectory, pick/place, rotation, and return-home plan from that target and those six PRAD values.
5. Studio plays the complete trajectory in the existing CAD view.
6. Only after the playback and software checks pass does Studio return the exact `high_plan` and `plan` with a SHA256 digest.
7. The controller verifies the response, rechecks the camera target, executes the approved high approach, checks its PRAD readback, and then executes the same returned plan. It does not rebuild IK after the simulation.

If Studio is absent, fails, times out, the camera becomes stale, or the response does not match the request, the controller stops before sending movement commands.

## Install

Extract this update into the existing project root, normally:

`%USERPROFILE%\Desktop\视觉标定`

The update overwrites only:
- `j1_loop_fixed_target.py`
- `j1_studio\studio.py`
- `j1_studio\plan_export.py`
- `j1_studio\run_live.py`

It adds:
- `j1_studio\simulation_gate.py`
- `j1_studio\test_simulation_gate.py`
- `j1_studio\start_j1_sim_gate.bat`

It also updates the bridge test. It does not replace the camera, pick, calibration, or detector files.

**Keep the existing `j1_studio\meshes` folder, `.venv`, and `.venv_ui`.** They are not included in this source patch. The uploaded source ZIP did not contain the STL mesh folder, so this patch cannot verify the actual CAD rendering on another machine.

## Start

1. Close any old J1 Studio window first. The launcher checks UDP port 47631 to avoid the previous `WinError 10048` conflict.
2. Run `j1_studio\start_j1_sim_gate.bat`.
3. Wait for Studio to initialize. The controller opens in a separate console.
4. Clear the robot work area and enter `YES` in the controller console.
5. Place the red block. Studio will calculate and play the full plan automatically.
6. The first integration run is deliberately limited to **one cycle** (`--max-cycles 1`).

After the first physical cycle has been checked, continuous operation can be enabled by changing `--max-cycles 1` to `--max-cycles 0` in the BAT file.

## Offline checks

From `j1_studio`:

```powershell
.\.venv_ui\Scripts\python.exe .\test_live_bridge.py
.\.venv_ui\Scripts\python.exe .\test_simulation_gate.py
```

Planner smoke test from the project root:

```powershell
.\.venv\Scripts\python.exe .\j1_studio\plan_export.py --root . --x 169.73 --y -52.79
```

The smoke test uses a nominal all-1500 PRAD start. The live gate instead uses the actual six PRAD values read from the robot for that cycle.

## Simulation boundary / known limitations

A green `SIMULATION PASS` means the IK solver and existing software checks accepted the trajectory: PWM range, adjacent PWM step, nominal finger-tip height, finite trajectory values, and exact return-home endpoint.

It does **not** mean:
- full-arm collision detection has passed (not implemented);
- the physical TCP has been calibrated to metrology accuracy;
- the cube will definitely be grasped or placed;
- the 004 tool-roll and 005 gripper meshes are animated (their PWM values are shown, but the current CAD view does not deform those meshes).

The existing IK solver currently rejects an out-of-range wrist solution; it does not yet search the alternate elbow/wrist branch. For example, the test target `(177.87, -33.27) mm` is rejected because the calculated wrist angle is `-91.31°`, outside the current `[-90°, +90°]` bound. This is an intentional stop, not a movement command.

Keep the physical emergency stop reachable. PRAD confirms servo position feedback, not successful grasp or placement.
