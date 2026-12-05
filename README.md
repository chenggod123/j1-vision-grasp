# 众灵 J1 视觉抓取 R6.1

当前有效控制链为 `j1_loop_fixed_target.py` → `j1_pick_v20.py` →
`j1_camera_v20.py`。J1 Studio 仿真门禁入口位于
`j1_studio/start_j1_sim_gate.bat`，详细变更见
`README_J1_SimGate_R6_0.md` 与 `README_R6_1_CameraHeartbeat.md`。

> 安全提示：`--execute` 和 `start_j1_sim_gate.bat` 会驱动真实机械臂。
> 首次使用应先完成离线测试与纯仿真，清空工作区并保持物理急停可用。
> Studio 的 PASS 只代表现有软件检查通过，不等于碰撞检测或抓取精度认证。

## 环境安装

建议使用 Python 3.11，并分别创建控制器环境和 UI 环境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements-grasp.txt

py -3.11 -m venv .\j1_studio\.venv_ui
.\j1_studio\.venv_ui\Scripts\python.exe -m pip install -r .\j1_studio\requirements-ui.txt
```

## 先做离线验证

以下规划命令不开相机、不连接串口：

```powershell
.\.venv\Scripts\python.exe .\j1_loop_fixed_target.py --dry-run --x 169.73 --y -52.79
```

硬件无关测试：

```powershell
.\.venv\Scripts\python.exe .\j1_studio\test_camera_heartbeat.py
.\j1_studio\.venv_ui\Scripts\python.exe .\j1_studio\test_simulation_gate.py
.\j1_studio\.venv_ui\Scripts\python.exe .\j1_studio\test_live_bridge.py
```

## 纯仿真

纯仿真会打开相机，但不连接 COM3，也不发送舵机指令。先在终端 A 启动 Studio：

```powershell
.\j1_studio\.venv_ui\Scripts\python.exe .\j1_studio\studio.py --live
```

再在终端 B 启动控制器：

```powershell
.\.venv\Scripts\python.exe .\j1_studio\run_live.py --simulate-only --max-cycles 1
```

## 真实首轮

确认机械臂周围无障碍且已完成上述验证后，才运行：

```powershell
.\j1_studio\start_j1_sim_gate.bat
```

该启动器固定使用 `--execute --max-cycles 1`，控制器仍会要求手动输入
`YES`。关闭 Studio 窗口不等于停止机械臂，紧急情况应使用物理急停或断开舵机电源。

`j1_camera_diagnostic.py`、`j1_occlusion_check.py` 和 `j1_vision_audit.py`
是相机只读现场工具；`j1_high_approach_capture.py` 输入 `YES` 后会连接并移动
真实机械臂，不应当作普通诊断脚本运行。

仓库保留正式标定矩阵和审计结果，但不包含原始 NPZ/PNG。若要重新标定，请将
原始文件放入 `data/CameraCalibration/`；该目录默认不提交。

## 历史：USB 相机平面标定

以下内容保留为最初平面标定阶段的记录，其中“无机械臂连接”仅指该阶段程序。

从零创建的 Python/OpenCV 项目。仅读取保存的 NPZ、原始 PNG，输出几何结果；无机械臂连接和舵机指令。
`vision project` 为工作区原有的空子目录，本项目代码位于当前工作区根目录。

项目环境位于 `.venv`。依赖见 `requirements.txt`；配置见 `calibration_config.json`。

已完成第一步数据检查。当前用户确认 A（0→6、图像向右）=+X，B（0→63、图像向下）=−Y，中心为底座 (160,0) mm。
`calibration_config.json` 已记录确认文字和第一步检查报告。正式拟合运行：

```powershell
.\.venv\Scripts\python.exe .\calibrate_plane.py fit
```

`fit` 读取已有 70 个角点，核对 NPZ/原图与第一步检查时的 SHA-256，**不再检测棋盘或更改角点**。
结果保存在 `outputs/` 下独立的带时间戳目录，包含 JSON/NPZ 正反向矩阵、数值公式、中文报告、全部角点理论/预测坐标 CSV、验证图片及源文件 SHA-256。
`calibration_result.json` 指向最近一次成功的正式结果，包含矩阵校验值。
每次运行创建新目录；不向下载目录写文件，不改动原始数据。缺少指定 NPZ/原图时明确停止，不使用虚构或静默替换的数据。

可直接换算给定原始像素，例如角点 0：

```powershell
.\.venv\Scripts\python.exe .\pixel_to_robot.py 504.984008789 302.587982178
```

Python 调用：

```python
from pixel_to_robot import PlanarCalibration

model = PlanarCalibration.from_file()
X_mm, Y_mm = model.pixel_to_robot(504.984008789, 302.587982178)
xy_mm = model.pixels_to_robot([[504.984008789, 302.587982178], [713.710754395, 303.824035645]])
```

像素原点为原始图像左上角，u 向右、v 向下。输入必须来自未缩放、未裁剪、未经新去畸变变换的 1280×720 图像。
CLI 会标注该点是否在 70 个标定角点的凸包内，凸包外为外推。仅适用于相机位置不变且目标位于标定平面。

局部几何采用 7×10 个内角点、15 mm 标称格长，图案中心局部坐标 (0,0)。
底座名义坐标为 `X=160+(c-3)*15`、`Y=-(r-4.5)*15`，c=i%7、r=i//7。
使用全部 70 个保存角点拟合原始像素→底座毫米的单应矩阵，使用其逆矩阵做坐标往返核对。
没有独立实测点时，拟合残差不能代表真实定位误差，也不能宣称精度达标。

当前方向已由用户确认；未发现记录中有已确认的相反约定，但没有独立实物轴向测量。
图案实际外框（120×165 mm）、底座参考位置及未参与拟合的点仍需独立实测。无精度达标结论。
本项目所有命令都只做文件和坐标处理，不采集相机、不连接机械臂、不发送运动指令。


当前新增实时视觉坐标验证入口：`realtime_coordinate_check.py`，或双击 `启动实时坐标验证.cmd`。
它复用 `red_cube_detector.py` 中从现有 `Downloads/red_cube_pick.py` 原样提取的 `detect_red`，
并只读已保存矩阵。当前帧无目标、断流或分辨率不符时清空坐标；不重复标定、不控制机械臂。
操作与手工核对方法见 `实时坐标验证说明.md`，运行输出保存在独立的 `realtime_runs/`。


视觉抓取集成入口：`visual_grasp_test.py --dry-run --start-vision`，或双击 `启动视觉抓取测试.cmd`。
复用已运行视觉源、正式矩阵、原厂IK数学公式与真实REPL/UART2桥接；默认不连接串口。
现场已读到有效目标，但40mm高度修正、实机TCP/关节映射/限位/抓取Z等缺实测依据，真实抓取仍被阻止。
参数缺项见 `grasp_profile.json`，源代码审计见 `integration_audit.json`，具体操作见 `集成检查与首次测试.md`。
15项离线集成测试通过，不能据此宣称实机抓取成功或精度达标。
