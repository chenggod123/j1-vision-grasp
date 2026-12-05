"""J1 Robot Studio / offline CAD preview and nominal trajectory playback."""
import os
os.environ['QT_API']='pyside6'
import sys,json,subprocess,math,time
from live_bridge import receiver, VERSION
from pathlib import Path
import numpy as np
from PySide6 import QtCore,QtWidgets
import pyvista as pv
from pyvistaqt import QtInteractor
import pyqtgraph as pg
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from rig import GROUPS,matrices
from simulation_gate import plan_digest, write_json_atomic

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUNTIME=HERE/'runtime'/'preflight'
READY_PATH=HERE/'runtime'/'studio_ready.json'
COLORS=['#38c9ff','#ffbd65','#69e1ad','#b69aff','#ff819e','#93a7c7']
STAGES={'HOME':'初始姿态','FACTORY_G3':'原厂姿态 G3','FACTORY_G4':'原厂姿态 G4','HIGH_APPROACH':'高位对准','DESCEND_TO_70':'下降 Z70','DESCEND_TO_55':'下降 Z55','DESCEND_TO_40':'下降 Z40','GRIP_CLOSE':'夹爪闭合','LIFT':'抬升','ROTATE_CW90':'顺时针 90°','PLACE_TO_70':'放置 Z70','PLACE_TO_55':'放置 Z55','GRIP_OPEN':'夹爪张开','RETREAT':'撤离','RETURN_HIGH':'返回高位','RETURN_HOME':'初始复位'}
NAMES=['底座','肩关节','肘关节','手腕','工具旋转','夹爪']
# 只表示 PWM 相对中位对应的名义舵机指令角，并非各关节的物理角度。
PWM_MIN,PWM_MAX=650,2350

def command_angle(pwm):
    return (pwm-1500)*270/2000

def nominal_fk(pwm,geometry):
    # 与 V2.0 _cad_model_fk 的名义 TCP 计算一致；手动预览不调用硬件接口。
    l0,l1,l2,l3=geometry
    q0,q1,q2,q3=[int(pwm[i]) for i in range(4)]
    yaw=math.radians((1500-q0)*270/2000)
    shoulder=math.radians((q1-1500)*270/2000+90)
    elbow=math.radians((q2-1500)*270/2000)
    wrist=math.radians((q3-1500)*270/2000)
    pitch=wrist+shoulder-elbow
    radius=l1*math.cos(shoulder)+l2*math.cos(shoulder-elbow)+l3*math.cos(pitch)
    z=l0+l1*math.sin(shoulder)+l2*math.sin(shoulder-elbow)+l3*math.sin(pitch)
    ox=2.0*math.cos(yaw)-0.75*math.sin(yaw)
    oy=-2.0*math.sin(yaw)-0.75*math.cos(yaw)
    return np.array([radius*math.cos(yaw)+oy,radius*math.sin(yaw)+ox,z])
STYLE='''QWidget{background:#0b111b;color:#dbe7f5;font-family:Microsoft YaHei UI;font-size:13px} QFrame#panel{background:#111c2b;border:1px solid #233449;border-radius:10px} QLabel{background:transparent} QLabel#heading{font-size:25px;font-weight:700;color:#ecf7ff} QLabel#section{font-size:14px;font-weight:700;color:#9cb9d2} QLabel#value{font-size:23px;font-weight:700;color:#46d8ef} QLabel#muted{color:#8da6bc} QPushButton{background:#1b3045;border:1px solid #35526c;border-radius:6px;padding:8px 14px} QPushButton:hover{background:#254760} QPushButton#primary{background:#087e9b;color:white;font-weight:700;border:1px solid #31c4de} QDoubleSpinBox,QComboBox{background:#152436;border:1px solid #304b64;border-radius:5px;padding:6px} QSlider::groove:horizontal{height:6px;background:#263a50;border-radius:3px} QSlider::handle:horizontal{background:#48d6ef;width:15px;margin:-5px 0;border-radius:7px} QSlider::sub-page:horizontal{background:#258eb2;border-radius:3px}'''

def label(text='',name=None):
    w=QtWidgets.QLabel(text)
    if name:w.setObjectName(name)
    return w

def panel(title):
    w=QtWidgets.QFrame();w.setObjectName('panel');l=QtWidgets.QVBoxLayout(w);l.setContentsMargins(12,10,12,12);l.setSpacing(7)
    l.addWidget(label(title,'section'));return w,l

def vmatrix(a):
    m=vtkMatrix4x4()
    for i in range(4):
        for j in range(4):m.SetElement(i,j,float(a[i,j]))
    return m

class Studio(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('J1 Robot Studio | R6.0 | Simulation preflight gate');self.resize(1440,880);self.setMinimumSize(1000,680)
        self.live=False;self.live_sock=None;self.live_last=None;self.live_session=None;self.live_seq=0;self.live_key=None;self.live_packet=None;self.live_controls=[];self.live_task_signature=None;self.live_plan_actor=None;self.live_plan_line=None;self.live_pick_dot=None;self.live_drop_dot=None;self.offline_target=None;self.frames=[];self.geometry=[92.5,104.,74.,138.6445];self.elapsed=0;self.path_actor=None;self.tcp_actor=None;self.marker_actors=[];self.actors={};self.started=False;self.manual=False;self.current_pwm=[1500]*6
        self.preflight_pending=None;self.preflight_data=None;self.preflight_busy=False
        root=QtWidgets.QWidget();self.setCentralWidget(root);layout=QtWidgets.QVBoxLayout(root);layout.setContentsMargins(14,12,14,12);layout.setSpacing(9)
        head=QtWidgets.QHBoxLayout();head.addWidget(label('J1  /  ROBOT STUDIO','heading'));head.addStretch();self.head_status=label('●  OFFLINE SIMULATION   |   无串口 · 无运动指令','muted');head.addWidget(self.head_status);self.live_button=QtWidgets.QPushButton('实机同步');self.live_button.clicked.connect(self.toggle_live);head.addWidget(self.live_button);layout.addLayout(head)
        split=QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal);layout.addWidget(split,1)
        left=QtWidgets.QWidget();ll=QtWidgets.QVBoxLayout(left);ll.setContentsMargins(0,0,0,0);ll.setSpacing(8);split.addWidget(left)
        view,vl=panel('01   /   CAD 三维运动预演');ll.addWidget(view,3);self.view_title=vl.itemAt(0).widget()
        self.view=QtInteractor(view);vl.addWidget(self.view.interactor,1);self.view.set_background('#101b29');self.view.enable_anti_aliasing('fxaa')
        # CAD reference from previously extracted assembly, with unverified link group mapping.
        for group,ids in GROUPS.items():
            for i in ids:
                mesh=pv.read(HERE/'meshes'/f'part_{i:02d}.stl')
                color='#63788c' if i in (90,110,130,15,18,17) else '#25a5b9' if i not in (16,23) else ('#343e50' if i==16 else '#46586e')
                self.actors[i]=(group,self.view.add_mesh(mesh,color=color,smooth_shading=True,show_edges=False,specular=.25,render=False))
        grid=[]
        for k in range(-250,301,25):
            grid.extend([[(k,-250,0),(k,250,0)],[(-250,k,0),(300,k,0)]])
        self.view.add_mesh(pv.Line((0,0,0),(260,0,0)),color='#d46a75',line_width=2,render=False)
        self.view.add_mesh(pv.Line((0,0,0),(0,250,0)),color='#68c6a5',line_width=2,render=False)
        for line in grid:self.view.add_mesh(pv.Line(*line),color='#26394c',opacity=.5,render=False)
        for group,actor in self.actors.values():actor.SetUserMatrix(vmatrix(matrices([1500]*6,self.geometry)[group]))
        self.view.add_axes();self.view.camera_position=[(620,-780,540),(40,0,150),(0,0,1)]
        self.view.camera.parallel_projection=True;self.view.camera.parallel_scale=320;self.view.reset_camera_clipping_range()
        vl.addWidget(label('真实 CAD / R2 舵机壳体与舵盘分离 / 名义 TCP；夹爪网格不做开合变形','muted'))
        curve,cl=panel('03   /   六路舵机 PWM 规划曲线');ll.addWidget(curve,2);self.curve_title=cl.itemAt(0).widget()
        self.plot=pg.PlotWidget(background='#111c2b');self.plot.showGrid(x=True,y=True,alpha=.18);self.plot.setLabel('left','PWM','μs');self.plot.setLabel('bottom','名义指令时间','s');self.plot.addLegend(offset=(8,5));cl.addWidget(self.plot,1)
        right=QtWidgets.QWidget();rl=QtWidgets.QVBoxLayout(right);rl.setContentsMargins(0,0,0,0);rl.setSpacing(8)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame);scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff);scroll.setMinimumWidth(350);scroll.setWidget(right);split.addWidget(scroll);split.setSizes([940,470])
        task,tl=panel('02   /   目标与任务规划');rl.addWidget(task);self.task_title=tl.itemAt(0).widget()
        row=QtWidgets.QHBoxLayout();self.x=QtWidgets.QDoubleSpinBox();self.y=QtWidgets.QDoubleSpinBox()
        for w,a,b,v in [(self.x,145,250,161.38),(self.y,-60,60,2.79)]:w.setRange(a,b);w.setDecimals(2);w.setValue(v);w.setSuffix(' mm')
        row.addWidget(label('X'));row.addWidget(self.x);row.addWidget(label('Y'));row.addWidget(self.y);tl.addLayout(row)
        go=QtWidgets.QPushButton('计算完整抓放轨迹');go.setObjectName('primary');go.clicked.connect(self.replan);tl.addWidget(go);self.live_controls.extend([go,self.x,self.y])
        self.summary=label('等待计算','muted');self.summary.setWordWrap(True);tl.addWidget(self.summary)
        self.target_note=label('离线输入坐标','muted');self.target_note.setWordWrap(True);tl.addWidget(self.target_note)
        telemetry,te=panel('04   /   舵机角度与手动预览');rl.addWidget(telemetry,1)
        self.stage=label('HOME','value');te.addWidget(self.stage)
        xyz=QtWidgets.QHBoxLayout();self.xyz=[]
        for key in ['X','Y','Z']:
            col=QtWidgets.QVBoxLayout();col.addWidget(label(f'{key} / mm','muted'));val=label('—','value');col.addWidget(val);self.xyz.append(val);xyz.addLayout(col)
        te.addLayout(xyz);self.servo=[];self.servo_sliders=[]
        note=label('角度为相对1500 μs中位的名义指令角。拖动即进入手动离线预览。','muted');note.setWordWrap(True);te.addWidget(note);self.joint_note=note
        for i,name in enumerate(NAMES):
            rr=QtWidgets.QHBoxLayout();tag=label(f'{i:03d}  {name}');tag.setStyleSheet(f'color:{COLORS[i]}');rr.addWidget(tag);rr.addStretch();v=label('0.0°  /  1500 μs');rr.addWidget(v);te.addLayout(rr);self.servo.append(v)
            joint=QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal);joint.setRange(PWM_MIN,PWM_MAX);joint.setValue(1500);joint.setSingleStep(1);joint.setPageStep(20);joint.setMinimumHeight(19)
            joint.setAccessibleName(f'{i:03d} {name} PWM');joint.setToolTip('仅虚拟姿态，非实机控制；004/005 暂仅显示指令值')
            joint.setStyleSheet(f'QSlider::sub-page:horizontal{{background:{COLORS[i]};border-radius:3px}} QSlider::handle:horizontal{{background:{COLORS[i]};width:14px;margin:-4px 0;border-radius:7px}}')
            self.servo_sliders.append(joint);self.live_controls.append(joint);te.addWidget(joint);joint.valueChanged.connect(lambda value,j=i:self.manual_move(j,value))
        self.claw=label('004/005 暂仅显示指令，CAD 尚未绑定工具旋转及夹爪开合。','muted');self.claw.setWordWrap(True);te.addWidget(self.claw)
        self.mode=label('轨迹预演模式','muted');self.mode.setWordWrap(True);te.addWidget(self.mode)
        restore=QtWidgets.QPushButton('恢复轨迹姿态');restore.clicked.connect(self.resume_plan);te.addWidget(restore);self.live_controls.append(restore)
        path,pl=panel('05   /   TCP 俯视轨迹');rl.addWidget(path,1);self.path_title=pl.itemAt(0).widget()
        self.top=pg.PlotWidget(background='#111c2b');self.top.setMinimumHeight(140);self.top.setAspectLocked();self.top.showGrid(x=True,y=True,alpha=.18);self.top.setLabel('bottom','X','mm');self.top.setLabel('left','Y','mm');pl.addWidget(self.top,1)
        bar=QtWidgets.QHBoxLayout();layout.addLayout(bar)
        self.play=QtWidgets.QPushButton('播放');self.play.setObjectName('primary');self.play.clicked.connect(self.toggle);bar.addWidget(self.play)
        reset=QtWidgets.QPushButton('回到起点');reset.clicked.connect(self.reset);bar.addWidget(reset)
        self.slider=QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal);self.slider.setRange(0,0);self.slider.valueChanged.connect(self.seek);bar.addWidget(self.slider,1)
        self.count=label('0 / 0','muted');bar.addWidget(self.count)
        self.speed=QtWidgets.QComboBox();self.speed.addItems(['0.5×','1×','2×','4×']);self.speed.setCurrentIndex(1);bar.addWidget(self.speed)
        self.timer=QtCore.QTimer(self);self.timer.setInterval(25);self.timer.timeout.connect(self.tick)
        self.live_controls.extend([self.play,reset,self.slider,self.speed]);self.rx_timer=QtCore.QTimer(self);self.rx_timer.setInterval(40);self.rx_timer.timeout.connect(self.poll_live)
        self.preflight_timer=QtCore.QTimer(self);self.preflight_timer.setInterval(150);self.preflight_timer.timeout.connect(self.poll_preflight);self.preflight_timer.start()
        self.replan()

    def replan(self):
        if self.live:return
        self.timer.stop();self.play.setText('播放')
        interpreter=ROOT/'.venv'/'Scripts'/'python.exe'
        if not interpreter.exists():interpreter=ROOT/'.venv'/'bin'/'python'
        try:
            proc=subprocess.run([str(interpreter),str(HERE/'plan_export.py'),'--root',str(ROOT),'--x',str(self.x.value()),'--y',str(self.y.value())],cwd=ROOT,capture_output=True,encoding='utf-8',errors='replace',timeout=30,env={**os.environ,'PYTHONIOENCODING':'utf-8'})
            if proc.returncode:raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            data=json.loads(proc.stdout.strip().splitlines()[-1]);self.geometry=data['geometry'];frames=data['frames'];assert len(frames)>1
        except Exception as e:
            self.summary.setText('规划失败（旧轨迹仅供查看）：'+str(e));self.play.setEnabled(False);return
        self.play.setEnabled(True);self.frames=frames;self.t=np.array([f['t_ms'] for f in frames]);self.points=np.array([f['tcp'] for f in frames]);pwm=np.array([f['pwm'] for f in frames]);self.drop=data['drop']
        self.summary.setText(f"{len(frames)-1} 批动作  /  {self.t[-1]/1000:.2f} s 名义时间\n放置 XY：{data['drop'][0]:.2f}, {data['drop'][1]:.2f} mm\n最低名义指尖：{data['min_tip']:.2f} mm  ·  最大 PWM 步差：{data['max_step']} μs")
        self.plot.clear()
        for i in range(6):self.plot.plot(self.t/1000,pwm[:,i],pen=pg.mkPen(COLORS[i],width=2),name=f'{i:03d}')
        self.cursor=pg.InfiniteLine(angle=90,pen=pg.mkPen('#e1f2ff',width=1));self.plot.addItem(self.cursor)
        self.top.clear();self.top.plot(self.points[:,0],self.points[:,1],pen=pg.mkPen('#27cee7',width=2));self.dot=self.top.plot([],[],symbol='o',symbolSize=10,symbolBrush='#f6c96b',pen=None)
        self.top.plot([data['pick'][0]],[data['pick'][1]],symbol='s',symbolBrush='#ff5669',symbolSize=10,pen=None)
        self.top.plot([self.drop[0]],[self.drop[1]],symbol='s',symbolBrush='#70efab',symbolSize=10,pen=None)
        if self.path_actor is not None:self.view.remove_actor(self.path_actor,render=False)
        if self.tcp_actor is not None:self.view.remove_actor(self.tcp_actor,render=False)
        for actor in self.marker_actors:self.view.remove_actor(actor,render=False)
        self.marker_actors=[]
        self.path_actor=self.view.add_mesh(pv.lines_from_points(self.points),color='#42d7ef',line_width=3,render=False)
        self.tcp_actor=self.view.add_mesh(pv.Sphere(radius=4),color='#ffd77c',render=False)
        for pt,c in [(data['pick'],'#e3485a'),(self.drop,'#4cd79c')]:
            cube=pv.Cube(center=(pt[0],pt[1],15),x_length=30,y_length=30,z_length=30)
            self.marker_actors.append(self.view.add_mesh(cube,color=c,opacity=.35,render=False))
        self.slider.setRange(0,len(frames)-1);self.reset()

    def render_pose(self,pwm,tcp,stage,index,elapsed):
        self.manual=(stage=='MANUAL')
        self.current_pwm=[int(round(float(n))) for n in pwm]
        mm=matrices(pwm,self.geometry)
        for group,actor in self.actors.values():actor.SetUserMatrix(vmatrix(mm[group]))
        if self.tcp_actor is not None:self.tcp_actor.SetPosition(*map(float,tcp))
        self.view.reset_camera_clipping_range();self.view.render()
        self.stage.setText('手动姿态' if self.manual else STAGES.get(stage,stage))
        self.count.setText('MANUAL  /  OFFLINE' if self.manual else f'{index} / {len(self.frames)-1}  |  {elapsed/1000:.2f} s')
        self.mode.setText('手动预览 · 未验证关节限位或碰撞 · 不发送任何指令' if self.manual else '轨迹预演模式 · 滑块随规划帧同步')
        for w,n in zip(self.xyz,tcp):w.setText(f'{n:.2f}')
        for w,slider,n in zip(self.servo,self.servo_sliders,pwm):
            w.setText(f'{command_angle(n):+.1f}°  /  {n:.0f} μs')
            # 程序播放时更新滑块，禁止触发手动控制回调。
            old=slider.blockSignals(True)
            try:
                if self.live:slider.setRange(min(PWM_MIN,int(n)),max(PWM_MAX,int(n)))
                else:slider.setRange(PWM_MIN,PWM_MAX)
                slider.setValue(int(round(float(n))))
            finally:slider.blockSignals(old)
        if hasattr(self,'cursor'):
            self.cursor.setVisible(not self.manual)
            if not self.manual:self.cursor.setValue(elapsed/1000)
        if hasattr(self,'dot'):self.dot.setData([tcp[0]],[tcp[1]])

    def manual_move(self,joint,value):
        if self.live or self.preflight_busy:return
        # 离线显示层：没有串口、相机或机械臂执行调用。
        self.timer.stop();self.play.setText('播放轨迹')
        pwm=list(self.current_pwm);pwm[joint]=int(value)
        self.render_pose(pwm,nominal_fk(pwm,self.geometry),'MANUAL',0,self.elapsed)

    def resume_plan(self):
        self.timer.stop();self.play.setText('播放')
        if self.frames:self.draw(self.elapsed)
        else:self.render_pose([1500]*6,nominal_fk([1500]*6,self.geometry),'MANUAL',0,0)

    def draw(self,elapsed):
        if not self.frames:return
        t=float(np.clip(elapsed,0,self.t[-1]));idx=int(np.searchsorted(self.t,t,side='right')-1);j=min(idx+1,len(self.frames)-1)
        f=0 if idx==j else (t-self.t[idx])/(self.t[j]-self.t[idx])
        a,b=self.frames[idx],self.frames[j]
        pwm=np.array(a['pwm'])*(1-f)+np.array(b['pwm'])*f;tcp=self.points[idx]*(1-f)+self.points[j]*f
        self.slider.blockSignals(True);self.slider.setValue(idx);self.slider.blockSignals(False)
        self.render_pose(pwm,tcp,b['stage'] if f>0 else a['stage'],idx,t)

    def seek(self,n):
        if self.frames and not self.preflight_busy:
            self.timer.stop();self.play.setText('播放');self.elapsed=float(self.t[n]);self.draw(self.elapsed)
    def reset(self):
        self.timer.stop();self.play.setText('播放');self.elapsed=0;self.draw(0)
    def toggle(self):
        if not self.frames or self.preflight_busy:return
        if self.timer.isActive():self.timer.stop();self.play.setText('播放')
        else:
            if self.elapsed>=self.t[-1]:self.elapsed=0
            if self.manual:self.draw(self.elapsed)
            self.timer.start();self.play.setText('暂停')
    def tick(self):
        if self.preflight_pending is not None and self.preflight_pending['cancel_path'].exists():
            self.timer.stop()
            self.fail_preflight("控制器已取消本轮仿真请求")
            return
        self.elapsed+=25*[.5,1,2,4][self.speed.currentIndex()];self.draw(self.elapsed)
        if self.elapsed>=self.t[-1]:
            self.timer.stop();self.play.setText('播放')
            if self.preflight_pending is not None:
                self.finish_preflight()
    def clear_live_plot(self):
        self.plot.clear();self.plot.setLabel('bottom','本轮经过时间','s')
        self.cmd_t=[];self.cmd_values=[];self.prad_t=[];self.prad_values=[];self.live_points=[]
        self.cmd_curves=[];self.prad_curves=[]
        for i,color in enumerate(COLORS):
            self.cmd_curves.append(self.plot.plot([],[],pen=pg.mkPen(color,width=1.6),name=f'{i:03d}'))
            self.prad_curves.append(self.plot.plot([],[],pen=None,symbol='o',symbolSize=6,symbolBrush=color,symbolPen=None))
        self.top.clear();self.live_xy=self.top.plot([],[],pen=pg.mkPen('#42d7ef',width=2));self.dot=self.top.plot([],[],symbol='o',symbolSize=9,symbolBrush='#ffd77c',pen=None)
        self.live_plan_line=self.top.plot([],[],pen=pg.mkPen('#879cf5',width=1.5,style=QtCore.Qt.PenStyle.DashLine))
        self.live_pick_dot=self.top.plot([],[],symbol='s',symbolSize=12,symbolBrush='#ff5669',pen=None)
        self.live_drop_dot=self.top.plot([],[],symbol='s',symbolSize=12,symbolBrush='#70efab',pen=None)
        if self.live_plan_actor is not None:self.view.remove_actor(self.live_plan_actor,render=False);self.live_plan_actor=None
        self.live_task_signature=None
        if self.path_actor is not None:self.view.remove_actor(self.path_actor,render=False);self.path_actor=None
        for actor in self.marker_actors:self.view.remove_actor(actor,render=False)
        self.marker_actors=[]
        if self.tcp_actor is not None:self.view.remove_actor(self.tcp_actor,render=False);self.tcp_actor=None
        self.tcp_actor=self.view.add_mesh(pv.Sphere(radius=4),color='#ffd77c',render=False);self.tcp_actor.SetVisibility(False)
        self.view.render()
        if hasattr(self,'cursor'):del self.cursor

    def sync_live_task(self, packet):
        """Update the observed task only; never call replan or send robot commands."""
        target=packet.get('target')
        source=packet.get('target_source')
        plan=packet.get('task_plan')
        drop=plan.get('drop') if plan else None
        status=packet['status']
        signature=(target,source,plan)
        if signature!=self.live_task_signature:
            for actor in self.marker_actors:self.view.remove_actor(actor,render=False)
            self.marker_actors=[]
            self.live_pick_dot.setData([],[]);self.live_drop_dot.setData([],[])
            self.live_plan_line.setData([],[])
            if self.live_plan_actor is not None:self.view.remove_actor(self.live_plan_actor,render=False);self.live_plan_actor=None
            if target is not None:
                for w,n in zip((self.x,self.y),target):
                    old=w.blockSignals(True)
                    try:w.setRange(min(-1000,n),max(1000,n));w.setSpecialValueText('');w.setValue(n)
                    finally:w.blockSignals(old)
            else:
                for w in (self.x,self.y):
                    old=w.blockSignals(True)
                    try:w.setRange(-1000,1000);w.setSpecialValueText('等待坐标');w.setValue(-1000)
                    finally:w.blockSignals(old)
            for pt,color,dot in ((target,'#ff5669',self.live_pick_dot),(drop,'#70efab',self.live_drop_dot)):
                if pt is None:continue
                dot.setData([pt[0]],[pt[1]])
                cube=pv.Cube(center=(pt[0],pt[1],15),x_length=30,y_length=30,z_length=30)
                self.marker_actors.append(self.view.add_mesh(cube,color=color,opacity=.65 if pt==target else .3,render=False))
            if plan and len(plan.get('poses',[]))>1:
                pts=np.asarray([nominal_fk(pwm,self.geometry) for pwm in plan['poses']])
                self.live_plan_line.setData(pts[:,0],pts[:,1])
                if np.any(np.linalg.norm(np.diff(pts,axis=0),axis=1)>0):
                    self.live_plan_actor=self.view.add_mesh(pv.lines_from_points(pts),color='#879cf5',line_width=2,opacity=.45,render=False)
            self.view.reset_camera_clipping_range();self.view.render()
            self.live_task_signature=signature
        if target is None:
            headline='等待相机目标'
        else:
            label_text='本轮锁定' if source=='LOCKED' else ('触发坐标（尚未锁定）' if source=='TRIGGER' else '遥测目标（锁定状态未知）')
            headline=f'{label_text} XY：{target[0]:.2f}, {target[1]:.2f} mm\n底座距离 R：{math.hypot(*target):.2f} mm'
        lines=[headline, '来源：UDP 遥测' if target is not None else '尚未接收本轮目标']
        if plan:
            lines.append(f"放置 XY：{drop[0]:.2f}, {drop[1]:.2f} mm" if drop else '放置坐标未提供')
            lines.append(f"抓放与复位：{plan['batches']} 批 · 高位进入：{plan['approach_batches']} 批")
            lines.append(f"抓放段名义指令时间：{plan['duration_ms']/1000:.2f} s")
            lines.append(f"抓取 Z{plan['pick_z_mm']:.0f} / 放置 Z{plan['place_z_mm']:.0f} mm" if plan['pick_z_mm'] is not None and plan['place_z_mm'] is not None else '高度数据未提供')
        else:lines.append('等待原控制器完成本轮规划')
        lines.append('状态：'+status)
        if packet.get('error'):lines.append(packet['error'])
        self.summary.setText('\n'.join(lines))
        self.target_note.setText('红方块：本轮目标位置；绿方块：名义放置区；紫色：接受的高位后规划；青色：指令/回读推算轨迹。方块是位置标记，不代表已夹取。')

    def toggle_live(self):
        if self.preflight_busy:
            QtWidgets.QMessageBox.warning(self,'仿真门禁进行中','当前运动计划正在仿真审核，不能中途退出同步。')
            return
        if self.live:
            self.rx_timer.stop();self.live_sock.close();self.live_sock=None;self.live=False
            self.task_title.setText('02   /   目标与任务规划');self.target_note.setText('离线输入坐标')
            if self.live_plan_actor is not None:self.view.remove_actor(self.live_plan_actor,render=False);self.live_plan_actor=None
            if self.offline_target is not None:
                for w,a,b,v in [(self.x,145,250,self.offline_target[0]),(self.y,-60,60,self.offline_target[1])]:
                    w.setSpecialValueText('');w.setRange(a,b);w.setValue(v)
            self.live_button.setText('实机同步');self.head_status.setText('● OFFLINE SIMULATION | 无串口 · 无运动指令')
            self.view_title.setText('01   /   CAD 三维运动预演');self.curve_title.setText('03   /   六路舵机 PWM 规划曲线');self.path_title.setText('05   /   TCP 俯视轨迹');self.joint_note.setText('角度为相对1500 μs中位的名义指令角。拖动即进入手动离线预览。');self.plot.setLabel('bottom','名义指令时间','s')
            for w in self.live_controls:w.setEnabled(True)
            self.frames=[];self.replan();return
        try:self.live_sock=receiver()
        except OSError as e:
            QtWidgets.QMessageBox.warning(self,'同步端口不可用',str(e));return
        self.rx_incompatible=None;self.rx_count=0;self.task_display_error=None
        self.offline_target=(self.x.value(),self.y.value());self.timer.stop();self.live=True;self.live_seq=0;self.live_session=None;self.live_key=None;self.live_last=None;self.live_packet=None
        for w in self.live_controls:w.setEnabled(False)
        self.live_button.setText('退出同步');self.head_status.setText('● LIVE FOLLOW | 只读 · 等待原程序')
        self.view_title.setText('01   /   CAD 实机指令 / PRAD 跟随');self.curve_title.setText('03   /   最近发送 PWM（线） · PRAD 阶段回读（点）');self.path_title.setText('05   /   名义 TCP 俯视轨迹（非实测）');self.joint_note.setText('同步期间禁止手动拖动；未发送的通道延用上次状态。角度仍为名义换算。')
        self.clear_live_plot();self.task_title.setText('02   /   实机目标与任务规划');self.sync_live_task({'target':None,'status':'WAITING'});self.stage.setText('等待数据');self.count.setText('LIVE / READ ONLY');self.mode.setText('等待数据；当前模型为上次离线姿态，不代表实机。')
        self.summary.setText('R6.0 等待仿真请求 · UDP仅显示实机遥测\n请在另一窗口启动 run_live.py。')
        for w in self.xyz+self.servo:w.setText('—')
        self.rx_timer.start()

    def poll_live(self):
        if not self.live:return
        packet=None;changed=False
        for _ in range(512):
            try:raw,_=self.live_sock.recvfrom(65535)
            except BlockingIOError:break
            except OSError:break
            try:
                d=json.loads(raw)
                if d.get('version') not in (1,VERSION):
                    self.rx_incompatible=d.get('version');continue
                self.rx_count+=1
                if d['session']!=self.live_session:
                    self.live_session=d['session'];self.live_seq=0;self.live_key=None
                if d['seq']<=self.live_seq:continue
                self.live_seq=d['seq'];self.live_last=time.monotonic()
                key=(d['session'],d.get('cycle_key'))
                if key!=self.live_key:
                    self.live_key=key;self.clear_live_plot();changed=True
                pose=d.get('pose');t=float(d['t'])
                if pose is not None and (len(pose)!=6 or not all(isinstance(n,(int,float)) and 0<=n<=3000 for n in pose)):continue
                if d['kind']=='command' and d.get('command') is not None:
                    self.cmd_t.append(t);self.cmd_values.append(d['command']);changed=True
                if d['kind']=='readback' and d.get('prad') is not None:
                    self.prad_t.append(t);self.prad_values.append(d['prad']);changed=True
                if pose is not None and d['kind'] in ('command','readback'):
                    self.live_points.append(nominal_fk(pose,self.geometry));changed=True
                packet=d
            except (ValueError,KeyError,TypeError,AttributeError,IndexError):continue
        if packet is not None:
            self.live_packet=packet
            try:
                self.sync_live_task(packet)
                self.task_display_error=None
            except Exception as exc:
                # Report real received coordinates even if a CAD actor fails.
                self.task_display_error=str(exc)
                self.summary.setText(f"UDP RX {self.rx_count} | XY={packet.get('target')} mm\n显示错误：{exc}")
            if changed:
                if self.cmd_values:
                    v=np.asarray(self.cmd_values)
                    for i,line in enumerate(self.cmd_curves):line.setData(self.cmd_t,v[:,i])
                if self.prad_values:
                    v=np.asarray(self.prad_values)
                    for i,line in enumerate(self.prad_curves):line.setData(self.prad_t,v[:,i])
                if self.live_points:
                    pts=np.asarray(self.live_points);self.live_xy.setData(pts[:,0],pts[:,1])
                    if len(pts)>1 and np.any(np.linalg.norm(np.diff(pts,axis=0),axis=1)>0):
                        if self.path_actor is not None:self.view.remove_actor(self.path_actor,render=False)
                        self.path_actor=self.view.add_mesh(pv.lines_from_points(pts),color='#42d7ef',line_width=2,render=False)
            pose=packet.get('pose')
            if pose is not None:
                self.tcp_actor.SetVisibility(True)
                self.render_pose(pose,nominal_fk(pose,self.geometry),packet['stage'],0,packet['t']*1000)
                source='最近一批指令目标 / 保持通道最近状态（非实际角度）' if packet['pose_source']=='COMMAND' else '最近一次 PRAD 回读（名义姿态）'
                self.mode.setText(source+' · 只读，不能控制机械臂')
                self.count.setText(f"LIVE  /  第 {packet['cycle']} 轮  |  {packet['t']:.2f} s")
            else:
                self.stage.setText('等待回读');self.mode.setText('暂无姿态数据；模型未更新。');self.count.setText('LIVE / READ ONLY')
                self.tcp_actor.SetVisibility(False)
                for w in self.xyz+self.servo:w.setText('—')
        if self.live_last is None:
            if self.rx_incompatible is not None:
                self.head_status.setText(f'● LIVE FOLLOW | UDP协议不匹配：{self.rx_incompatible}，请更新发送端')
            else:
                self.head_status.setText('● LIVE FOLLOW | 等待 UDP · RX 0')
        if self.live_last is not None:
            age=time.monotonic()-self.live_last
            status=self.live_packet['status'] if self.live_packet else ''
            if status=='SESSION_ENDED':msg='原程序已结束 · 保留最后姿态'
            elif status=='STOPPED_OR_FAILED':msg='原程序停止 / 失败 · 检查日志'
            elif status.startswith('COMMANDS_SENT_HOME'):msg='本轮结束 · 等待下轮 / Q退出原程序'
            elif age>2:msg=f'{age:.1f}s 无新遥测 · 姿态冻结（可能在等待目标）'
            else:msg='正在接收 · 仅显示已发送指令 / PRAD'
            self.head_status.setText('● LIVE FOLLOW | '+msg+f' · RX {self.rx_count}')

    def _preflight_response(self, request_id, status, *, data=None, error=""):
        response_path=RUNTIME/f'{request_id}.response.json'
        if status=='PASS':
            response={
                'schema':1,'request_id':request_id,'status':'PASS',
                'plan_sha256':plan_digest(data['high_plan'],data['plan'],data['checks']),
                'checks':data['checks'],'source':data.get('source',''),
                'simulation_scope':data.get('simulation_scope',''),
                'high_plan':data['high_plan'],'plan':data['plan'],
            }
        else:
            response={'schema':1,'request_id':request_id,'status':'FAIL','error':str(error)[:1000]}
        write_json_atomic(response_path,response)

    def _set_plan_data(self,data):
        frames=data['frames']
        if not isinstance(frames,list) or len(frames)<2:
            raise RuntimeError('仿真轨迹帧不足')
        self.geometry=data['geometry'];self.frames=frames
        self.t=np.array([f['t_ms'] for f in frames],dtype=float)
        self.points=np.array([f['tcp'] for f in frames],dtype=float)
        pwm=np.array([f['pwm'] for f in frames],dtype=float)
        self.drop=data['drop']
        self.plot.clear()
        for i in range(6):
            self.plot.plot(self.t/1000,pwm[:,i],pen=pg.mkPen(COLORS[i],width=2),name=f'{i:03d}')
        self.cursor=pg.InfiniteLine(angle=90,pen=pg.mkPen('#e1f2ff',width=1));self.plot.addItem(self.cursor)
        self.top.clear()
        self.top.plot(self.points[:,0],self.points[:,1],pen=pg.mkPen('#27cee7',width=2))
        self.dot=self.top.plot([],[],symbol='o',symbolSize=10,symbolBrush='#f6c96b',pen=None)
        self.top.plot([data['pick'][0]],[data['pick'][1]],symbol='s',symbolBrush='#ff5669',symbolSize=10,pen=None)
        self.top.plot([self.drop[0]],[self.drop[1]],symbol='s',symbolBrush='#70efab',symbolSize=10,pen=None)
        if self.path_actor is not None:self.view.remove_actor(self.path_actor,render=False)
        if self.tcp_actor is not None:self.view.remove_actor(self.tcp_actor,render=False)
        for actor in self.marker_actors:self.view.remove_actor(actor,render=False)
        self.marker_actors=[]
        self.path_actor=self.view.add_mesh(pv.lines_from_points(self.points),color='#42d7ef',line_width=3,render=False)
        self.tcp_actor=self.view.add_mesh(pv.Sphere(radius=4),color='#ffd77c',render=False)
        for pt,c in [(data['pick'],'#e3485a'),(self.drop,'#4cd79c')]:
            cube=pv.Cube(center=(pt[0],pt[1],15),x_length=30,y_length=30,z_length=30)
            self.marker_actors.append(self.view.add_mesh(cube,color=c,opacity=.35,render=False))
        self.slider.setRange(0,len(frames)-1)
        self.elapsed=0
        self.draw(0)
        self.view.reset_camera_clipping_range();self.view.render()

    def poll_preflight(self):
        if self.preflight_busy:
            return
        RUNTIME.mkdir(parents=True,exist_ok=True)
        for request_path in sorted(RUNTIME.glob('*.request.json'),key=lambda p:p.stat().st_mtime):
            request_id=request_path.name[:-len('.request.json')]
            cancel_path=RUNTIME/f'{request_id}.cancel'
            response_path=RUNTIME/f'{request_id}.response.json'
            if cancel_path.exists() or response_path.exists():
                continue
            processing_path=RUNTIME/f'{request_id}.processing.json'
            try:
                os.replace(request_path,processing_path)
            except FileNotFoundError:
                continue
            try:
                request=json.loads(processing_path.read_text(encoding='utf-8'))
                if request.get('schema')!=1 or request.get('request_id')!=request_id:
                    raise RuntimeError('仿真请求协议或ID无效')
                interpreter=ROOT/'.venv'/'Scripts'/'python.exe'
                if not interpreter.exists():interpreter=ROOT/'.venv'/'bin'/'python'
                if not interpreter.exists():interpreter=Path(sys.executable)
                command=[
                    str(interpreter),str(HERE/'plan_export.py'),
                    '--root',str(ROOT),'--request',str(processing_path)
                ]
                proc=subprocess.run(
                    command,cwd=ROOT,capture_output=True,encoding='utf-8',
                    errors='replace',timeout=60,
                    env={**os.environ,'PYTHONIOENCODING':'utf-8'}
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or '仿真规划进程失败')
                data=json.loads(proc.stdout.strip().splitlines()[-1])
                if data.get('request_id')!=request_id:
                    raise RuntimeError('规划器返回的请求ID不匹配')
                if not data.get('checks',{}).get('pass',False):
                    raise RuntimeError('轨迹约束检查未通过：'+str(data.get('checks')))
                if cancel_path.exists():
                    raise RuntimeError('控制器已取消本轮请求')
                self.preflight_pending={
                    'request_id':request_id,'response_path':response_path,
                    'cancel_path':cancel_path,'processing_path':processing_path
                }
                self.preflight_data=data;self.preflight_busy=True
                self._set_plan_data(data)
                self.speed.setCurrentIndex(3)
                self.play.setEnabled(False);self.slider.setEnabled(False);self.speed.setEnabled(False)
                for control in self.servo_sliders:control.setEnabled(False)
                self.summary.setText(
                    f"仿真审核中：{len(data['frames'])-1}批动作，"
                    f"名义时长{self.t[-1]/1000:.2f}s（4×播放）\n"
                    f"抓取XY：{data['pick'][0]:.2f}, {data['pick'][1]:.2f}mm；"
                    f"放置XY：{data['drop'][0]:.2f}, {data['drop'][1]:.2f}mm\n"
                    f"最大相邻PWM步差：{data['max_step']}us；"
                    f"最低名义指尖：{data['min_tip']:.2f}mm"
                )
                self.target_note.setText(
                    '仿真门禁：IK/可达性、PWM范围、单步变化、名义指尖高度、'
                    '轨迹连续性和初始姿态复位检查。当前模型尚无全臂碰撞检测。'
                )
                self.stage.setText('仿真审核中')
                self.mode.setText('Studio正在播放完整轨迹；控制器等待PASS，尚未发送机械臂运动指令。')
                self.head_status.setText('● SIMULATION PRE-FLIGHT | 正在审核')
                self.timer.start()
            except Exception as exc:
                self.timer.stop()
                self.preflight_pending=None;self.preflight_data=None;self.preflight_busy=False
                for control in [self.play,self.slider,self.speed,*self.servo_sliders]:
                    control.setEnabled(not self.live)
                self._preflight_response(request_id,'FAIL',error=repr(exc))
                self.summary.setText('仿真拒绝：'+str(exc))
                self.stage.setText('SIMULATION BLOCKED')
                self.mode.setText('仿真未通过；控制器不会开始运动。')
                self.head_status.setText('● SIMULATION BLOCKED | 未授权运动')
            return

    def finish_preflight(self):
        if self.preflight_pending is None or self.preflight_data is None:
            return
        pending=self.preflight_pending;data=self.preflight_data
        if pending['cancel_path'].exists():
            self.fail_preflight('控制器已取消本轮仿真请求')
            return
        self._preflight_response(pending['request_id'],'PASS',data=data)
        self.preflight_pending=None;self.preflight_data=None;self.preflight_busy=False
        for control in [self.play,self.slider,self.speed,*self.servo_sliders]:
            control.setEnabled(not self.live)
        self.stage.setText('SIMULATION PASS')
        self.mode.setText('仿真PASS：IK与轨迹软件约束检查通过；不包含全臂碰撞检测或真实夹取验证。')
        self.summary.setText(
            f"SIMULATION PASS · {len(self.frames)-1}批轨迹\n"
            f"最大相邻PWM步差：{data['max_step']}us；"
            f"最低名义指尖：{data['min_tip']:.2f}mm\n"
            f"计划SHA256：{plan_digest(data['high_plan'],data['plan'],data['checks'])[:24]}…\n"
            '控制器现可执行这份已审核计划。'
        )
        self.head_status.setText('● SIMULATION PASS | 已返回同一份运动计划')
        self.view.render()

    def fail_preflight(self,error):
        if self.preflight_pending is None:
            return
        pending=self.preflight_pending
        try:self._preflight_response(pending['request_id'],'FAIL',error=error)
        except Exception:pass
        self.timer.stop()
        self.preflight_pending=None;self.preflight_data=None;self.preflight_busy=False
        for control in [self.play,self.slider,self.speed,*self.servo_sliders]:
            control.setEnabled(not self.live)
        self.stage.setText('SIMULATION BLOCKED')
        self.mode.setText('仿真未通过；控制器不得执行抓取动作。')
        self.summary.setText('仿真拒绝：'+str(error))
        self.head_status.setText('● SIMULATION BLOCKED | 未授权运动')

    def mark_ready(self):
        RUNTIME.mkdir(parents=True,exist_ok=True)
        READY_PATH.parent.mkdir(parents=True,exist_ok=True)
        write_json_atomic(READY_PATH,{'pid':os.getpid(),'ready_unix':time.time(),'mode':'J1_STUDIO_PREFLIGHT_GATE'})

    def closeEvent(self,event):
        if self.preflight_pending is not None:
            self.fail_preflight('J1 Studio窗口关闭')
        self.preflight_timer.stop();self.rx_timer.stop()
        if self.live_sock is not None:self.live_sock.close()
        try:
            if READY_PATH.exists():READY_PATH.unlink()
        except OSError:pass
        self.timer.stop();self.view.close();event.accept()

if __name__=='__main__':
    auto_live='--live' in sys.argv
    sys.argv=[arg for arg in sys.argv if arg!='--live']
    app=QtWidgets.QApplication(sys.argv);app.setStyle('Fusion');app.setStyleSheet(STYLE);pg.setConfigOptions(antialias=True,foreground='#adc3d8');win=Studio();win.show()
    QtCore.QTimer.singleShot(0,win.mark_ready)
    if auto_live:QtCore.QTimer.singleShot(0,win.toggle_live)
    sys.exit(app.exec())
