"""CAD assembly rig R2. Split motor housings from output horns before binding."""
import numpy as np
import math
CAD_TO_WORLD=np.array([[0,0,-1,60.727],[0,1,0,55],[1,0,0,-26],[0,0,0,1]],dtype=float)
# 90/91 = part 09 body/horns; 110/111 = part 11 body/horns;
# 130/131 = part 13 body/horns. The elbow motor body belongs to the
# downstream bracket, unlike its output horns. All meshes retain STEP coordinates.
GROUPS={0:[1,2,3,4,7,18,19,20,21,22,23],1:[5,6,8,90],2:[91,10,111],3:[110,12,130],4:[131,14,15,16,17]}
# Measured CAD output-disc centres along original STEP +X. The pitch axes
# are parallel to original STEP Y, through Z=60.727 mm.
CAD_PIVOTS=[(118.5,-55.0,60.727),(222.5,-55.0,60.727),(296.5,-55.0,60.727)]
PIVOTS=[(CAD_TO_WORLD@np.array([*p,1.0]))[:3] for p in CAD_PIVOTS]
def tr(x,y,z):
    m=np.eye(4);m[:3,3]=[x,y,z];return m
def ry(deg):
    a=math.radians(deg);c,s=math.cos(a),math.sin(a)
    return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])
def rz(deg):
    a=math.radians(deg);c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
def turns(pwm):
    return [(1500-pwm[0])*.135, -(pwm[1]-1500)*.135, (pwm[2]-1500)*.135, -(pwm[3]-1500)*.135]
def around(p,angle):
    return tr(*p)@ry(angle)@tr(*(-p))
def matrices(pwm,geometry):
    # Render pivots come from the CAD assembly, not planner geometry.
    q0,q1,q2,q3=turns(pwm)
    yaw=rz(q0)
    shoulder=yaw@around(PIVOTS[0],q1)
    elbow=shoulder@around(PIVOTS[1],q2)
    wrist=elbow@around(PIVOTS[2],q3)
    return [CAD_TO_WORLD,yaw@CAD_TO_WORLD,shoulder@CAD_TO_WORLD,elbow@CAD_TO_WORLD,wrist@CAD_TO_WORLD]
