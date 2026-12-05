# J1 R6.1 — Camera Heartbeat Correction

这是对现有 R6.0 仿真门禁工程的局部覆盖补丁，不是完整项目包。

## 修复内容
- `camera_at`：相机采集线程每次成功读取并发布有效帧时更新。
- `frame_at`：保留为主线程已经处理的帧时间，继续供目标重新确认使用。
- `vision_at`：记录主线程完成一帧视觉处理的时间。
- 运动执行和 Studio 仿真等待的 2 秒看门狗改用 `camera_at`。
- 相机读取失败不会刷新 `camera_at`；2 秒真实断流保护仍然保留。
- 不修改相机采集模块、目标检测、标定、IK、PWM 轨迹、抓放步骤或仿真 PASS/SHA256 规则。

## 安装
在项目根目录 `%USERPROFILE%\Desktop\视觉标定` 解压覆盖。覆盖前先备份：
- `j1_loop_fixed_target.py`
- `j1_studio\simulation_gate.py`
- `j1_studio\test_simulation_gate.py`

## 离线测试
从项目根目录执行：

```powershell
.\.venv\Scripts\python.exe .\j1_studio\test_camera_heartbeat.py
.\.venv_ui\Scripts\python.exe .\j1_studio\test_simulation_gate.py
.\.venv_ui\Scripts\python.exe .\j1_studio\test_live_bridge.py
```

这些测试不打开 USB 相机、不连接 COM3、不驱动机械臂。
`latest_state.json` 新增 `camera_frame_age_s`、`vision_update_age_s`、`camera_error` 诊断字段。

**本补丁只完成离线代码和协议测试，不代表已在真实相机/机械臂上验证。首次运行请先使用相机预览模式，不要直接 `--execute`。**
