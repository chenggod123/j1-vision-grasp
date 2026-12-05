@echo off
setlocal
chcp 65001 >nul

set "STUDIO_DIR=%~dp0"
for %%I in ("%STUDIO_DIR%..") do set "ROOT=%%~fI"
set "STUDIO_PY=%STUDIO_DIR%.venv_ui\Scripts\python.exe"
set "CTRL_PY=%ROOT%\.venv\Scripts\python.exe"
set "READY=%STUDIO_DIR%runtime\studio_ready.json"

if not exist "%STUDIO_PY%" (
    echo [错误] 找不到Studio环境：%STUDIO_PY%
    pause
    exit /b 1
)
if not exist "%CTRL_PY%" (
    echo [错误] 找不到控制器环境：%CTRL_PY%
    pause
    exit /b 1
)

netstat -ano -p udp | findstr ":47631" >nul
if not errorlevel 1 (
    echo [错误] UDP 47631 已被占用，可能已有J1 Studio在运行。
    echo 请先关闭旧Studio窗口，再重新启动本脚本。
    pause
    exit /b 1
)

if not exist "%STUDIO_DIR%runtime" mkdir "%STUDIO_DIR%runtime"
if exist "%READY%" del /q "%READY%" >nul 2>nul

cd /d "%STUDIO_DIR%"
echo [1/3] 启动J1 Studio（实时只读同步 + 仿真门禁）...
start "J1 Robot Studio" "%STUDIO_PY%" "%STUDIO_DIR%studio.py" --live

echo [2/3] 等待Studio完成初始化...
for /l %%I in (1,1,90) do (
    if exist "%READY%" goto STUDIO_READY
    timeout /t 1 /nobreak >nul
)
echo [错误] 90秒内Studio未就绪。没有启动机械臂控制程序。
pause
exit /b 1

:STUDIO_READY
echo [3/3] Studio已就绪，启动视觉抓取控制器。
echo 首次集成测试限制为1轮；控制台仍需手动输入YES。
start "J1 Vision Controller" cmd /k ""%CTRL_PY%" "%STUDIO_DIR%run_live.py" --execute --max-cycles 1"

echo.
echo 已启动两个独立进程：
echo   J1 Studio       - 计算IK、播放轨迹、返回PASS/FAIL
echo   J1 Controller   - 识别目标、等待PASS、执行同一份计划
echo.
echo 若Studio未通过仿真，控制器不会发送机械臂运动指令。
echo 请保持Studio窗口运行，并在控制器窗口检查相机与输入YES。
pause
