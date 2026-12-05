# -*- coding: utf-8 -*-
"""J1 camera-only A/B audit. No serial connection or robot motion; no production file changes."""
import json
import math
import queue
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import j1_camera_v20 as base

ROOT = Path(__file__).resolve().parent
STAGES = [('empty', None), ('P1', (160., 7.5)), ('P2', (175., 22.5)), ('P3', (160., -22.5))]
WINDOW = 'J1 CAMERA ONLY - SPACE to sample / Q to quit'


def alternative(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 150, 55), (12, 255, 255)) | cv2.inRange(hsv, (168, 150, 55), (179, 255, 255))
    b, g, r = (img[:, :, i].astype(np.int16) for i in range(3))
    mask[(r - np.maximum(b, g)) < 70] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        area = float(cv2.contourArea(c))
        x, y, w, h = cv2.boundingRect(c)
        if area < 140 or w < 10 or h < 10 or not .55 <= w / h <= 2.2:
            continue
        m = cv2.moments(c)
        if m['m00']:
            candidates.append(dict(x=m['m10']/m['m00'], y=m['m01']/m['m00'], box=(x,y,w,h), area=area))
    return max(candidates, key=lambda c: c['area']) if candidates else None


def measure(det, model):
    if det is None or not model.within_calibration_hull(det['x'],det['y']):
        return None
    u, v = float(det['x']), float(det['y'])
    return dict(uv=[u,v], xy=list(model.pixel_to_robot(u,v)), box=list(map(int,det['box'])), area=float(det['area']))


def summary(rows, key, expected):
    values = [r[key]['xy'] for r in rows if r[key] is not None]
    out = {'frames':len(rows),'detected':len(values),'missing':len(rows)-len(values)}
    if not values:
        return out
    points = np.asarray(values, dtype=float)
    med = np.median(points,axis=0)
    distances = np.linalg.norm(points-med,axis=1)
    out.update(median_xy=med.tolist(), max_from_median_mm=float(distances.max()),
               max_pairwise_mm=float(np.linalg.norm(points[:,None,:]-points[None,:,:],axis=2).max()))
    if expected is not None:
        out['offset_from_board_mark_xy_mm']=(med-np.asarray(expected)).tolist()
        out['offset_from_board_mark_mm']=float(np.linalg.norm(med-expected))
    return out


def board_pixel(model, xy):
    p = cv2.perspectiveTransform(np.array([[xy]],np.float32),np.linalg.inv(model.homography))[0,0]
    return tuple(int(round(a)) for a in p)


def draw(img, model, expected, old, new, message):
    image = img.copy()
    if expected is not None and model.ready:
        u,v = board_pixel(model,expected)
        cv2.drawMarker(image,(u,v),(255,255,0),cv2.MARKER_CROSS,45,2)
        cv2.circle(image,(u,v),36,(255,255,0),1)
    for d, color in [(old,(0,255,0)),(new,(0,165,255))]:
        if d is None: continue
        x,y,w,h=d['box']; u,v=map(lambda z:int(round(z)),d['uv'])
        cv2.rectangle(image,(x,y),(x+w,y+h),color,2)
        cv2.drawMarker(image,(u,v),color,cv2.MARKER_CROSS,15,1)
    cv2.rectangle(image,(0,0),(image.shape[1],76),(20,20,20),-1)
    cv2.putText(image,message,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(image,'Green: current detector | Orange: trial | Cyan: board mark',(12,55),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    cv2.imshow(WINDOW,image)


def main():
    saved = base.PlanarCalibration.from_file()
    model = base.LiveBoardCalibration(saved.width,saved.height)
    out = ROOT / ('vision_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    stream = base.CameraStream(0,model.width,model.height,'dshow')
    report = {'mode':'CAMERA_ONLY_NO_SERIAL', 'trial':'S>=150 and R-max(B,G)>=70', 'samples':[], 'alignment_note':'Cube bottom center manually aligned to board mark. Offset includes placement, calibration and top-face parallax.'}
    stream.start()
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(model.width,1200), min(model.height,720))
    calibration_start=time.monotonic()
    last_packet=time.monotonic()
    index=0; rows=[]; sampling_started=None; snapshots=0; last_t=-1
    print('仅相机测试；不连接串口，不修改原程序。先完整露出棋盘格。',flush=True)
    instructions=['空棋盘：移走红块，保持静止，按空格。', 'P1：将红块底面中心对准青色十字对应的棋盘交点，手离开后按空格。','P2：移动红块至新青色十字对应交点，手离开后按空格。','P3：移动红块至新青色十字对应交点，手离开后按空格。']
    try:
        while index<len(STAGES):
            try:
                t,frame,error=stream.packets.get(timeout=.10)
            except queue.Empty:
                if time.monotonic()-last_packet>8: raise RuntimeError('相机8秒没有新画面')
                if cv2.waitKey(1)&255 in (27,ord('q'),ord('Q')): break
                continue
            last_packet=time.monotonic()
            if frame is None: raise RuntimeError(error)
            if frame.shape[:2]!=(model.height,model.width): raise RuntimeError(f'相机分辨率不符: {frame.shape[:2]}')
            if not model.ready:
                if model.calibrate_from_frame(frame):
                    report['calibration']=model.as_dict()
                    base.image_write(out/'board_raw.png',frame)
                    print(f'棋盘标定RMS={model.rms_mm:.3f}mm。{instructions[index]}',flush=True)
                else:
                    draw(frame,model,None,None,None,'Expose full board: calibrating...')
                    if cv2.waitKey(1)&255 in (27,ord('q'),ord('Q')): break
                    if time.monotonic()-calibration_start>60: raise RuntimeError('60秒未完成棋盘标定')
                    continue
            name, expected=STAGES[index]
            old=measure(base.detect_red(frame),model)
            new=measure(alternative(frame),model)
            msg=f'{name}: align cube and press SPACE' if expected else 'EMPTY: remove cube and press SPACE'
            if sampling_started is not None:
                elapsed=time.monotonic()-sampling_started
                if t>last_t and t>=sampling_started:
                    rows.append({'elapsed_s':float(elapsed),'current':old,'trial':new})
                    last_t=t
                    if snapshots<3 and elapsed>=snapshots*2:
                        base.image_write(out/f'{name}_{snapshots+1}_raw.png',frame)
                        snapshots+=1
                msg=f'{name}: collecting, do not move ({elapsed:.1f} s / 5 s)'
                if elapsed>=5 and len(rows)>=20:
                    stage={'name':name,'board_mark_xy':expected,'current':summary(rows,'current',expected),'trial':summary(rows,'trial',expected),'frames':rows}
                    report['samples'].append(stage)
                    print(f'[{name}] '+json.dumps({k:v for k,v in stage.items() if k!='frames'},ensure_ascii=False),flush=True)
                    index+=1; sampling_started=None; rows=[]; snapshots=0; last_t=-1
                    if index==len(STAGES): break
                    print(instructions[index],flush=True)
                    continue
                if elapsed>15: raise RuntimeError('15秒未取得至少20帧新图像')
            draw(frame,model,expected,old,new,msg)
            key=cv2.waitKey(1)&255
            if key in (27,ord('q'),ord('Q')): break
            if key==32 and sampling_started is None:
                sampling_started=time.monotonic(); rows=[]; snapshots=0; last_t=-1
    except KeyboardInterrupt:
        print('用户中止。',flush=True)
    finally:
        stream.stop()
        stream.thread.join(timeout=3)
        cv2.destroyAllWindows()
        report['complete']=len(report['samples'])==len(STAGES)
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        zip_path=shutil.make_archive(str(out),'zip',root_dir=out)
        print(f'诊断报告: {zip_path}',flush=True)
    return 0 if report['complete'] else 1

if __name__=='__main__':
    raise SystemExit(main())
