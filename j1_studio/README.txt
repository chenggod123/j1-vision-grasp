J1 ROBOT STUDIO V1 / OFFLINE CAD PLAYBACK

Extract j1_studio into the existing project directory (where the existing .venv and j1_loop_fixed_target.py live).
Create a separate UI virtual environment and install requirements-ui.txt in that environment.
Launch studio.py using the UI interpreter. The application invokes plan_export.py using the original project's .venv interpreter for offline planning only.
No changes are made to existing project files. No camera or serial connection is opened by Studio. No motion commands are sent.

CAD source: previously extracted Jibot1 STEP assembly, 23 STL parts. Link grouping and axes inferred from existing nominal model; not physically calibrated. Gripper mesh is rigid; channel 005 shows command PWM only. Channel 004 is recorded but the mesh does not rotate about that channel. The trajectory is nominal TCP from the existing FK at PWM command frames, with linear display interpolation between frames. No collision/dynamics simulation. Plot time is command duration only, not elapsed real cycle time.

Validation of plan adapter on recovered V2.0 files: (161.38,2.79) gives 164 motion commands, 40us max adjacent PWM step, 13.73mm nominal minimum fingertip height, and return to all 1500us. (191.33,40.74) is rejected by original joint-angle check. Syntax tested; Windows Qt/VTK GUI is not tested in the build environment. Local camera/detector code may differ from recovered files: your local existing code is used, not replaced.
