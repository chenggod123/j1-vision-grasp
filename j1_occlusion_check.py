"""Read-only camera test using the saved calibration from the failed run."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from red_cube_detector import detect_red


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--phase', required=True, choices=['high', 'home'])
    p.add_argument('--reference', nargs=2, type=float, required=True)
    args = p.parse_args()
    cal = json.loads((args.run / 'live_board_calibration.json').read_text(encoding='utf-8-sig'))
    meta = json.loads((args.run / 'run_metadata.json').read_text(encoding='utf-8-sig'))
    width, height = map(int, meta['required_frame_size_px'])
    H = np.asarray(cal['homography_pixel_to_base_mm'], dtype=np.float64)
    hull = cv2.convexHull(np.asarray(cal['image_corners_px'], dtype=np.float32).reshape(-1, 1, 2))
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        raise ValueError('Invalid saved homography')
    cap = cv2.VideoCapture(int(meta.get('camera', 0)), cv2.CAP_DSHOW)
    rows, example, annotated = [], None, None
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera cannot open. Close other camera programs.')
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f'[CAMERA ONLY] {args.phase}; no serial, no motion.', flush=True)
        start = time.monotonic()
        while time.monotonic() - start < 7:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError('Camera read failed')
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f'Unexpected resolution: {frame.shape[:2]}')
            if time.monotonic() - start < 2:
                continue
            d = detect_red(frame)
            rec = None
            if d is not None:
                u, v = float(d['x']), float(d['y'])
                if cv2.pointPolygonTest(hull, (u, v), False) >= 0:
                    xy = cv2.perspectiveTransform(np.array([[[u,v]]], dtype=np.float32), H)[0,0]
                    rec = dict(xy=list(map(float, xy)), uv=[u,v], box=list(map(int,d['box'])), area=float(d['area']))
            rows.append(rec)
            example = frame.copy()
            annotated = frame.copy()
            if rec:
                x,y,w,h=rec['box']; u,v=map(lambda t:int(round(t)), rec['uv'])
                cv2.rectangle(annotated,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.drawMarker(annotated,(u,v),(0,255,0),cv2.MARKER_CROSS,20,2)
    finally:
        cap.release()
    valid=[r for r in rows if r is not None]
    out=dict(phase=args.phase,reference=args.reference,frames=len(rows),detected=len(valid),median_xy=None,median_area_px=None,offset_from_locked_mm=None,max_from_median_mm=None)
    if valid:
        pts=np.asarray([r['xy'] for r in valid]); med=np.median(pts,axis=0)
        out.update(median_xy=med.tolist(), median_area_px=float(np.median([r['area'] for r in valid])), offset_from_locked_mm=float(np.linalg.norm(med-args.reference)), max_from_median_mm=float(np.linalg.norm(pts-med,axis=1).max()))
    prefix=args.run / ('occlusion_'+args.phase)
    prefix.with_suffix('.json').write_text(json.dumps(dict(summary=out,samples=rows),indent=2),encoding='utf-8')
    for suffix,img in [('_raw.png',example),('_overlay.png',annotated)]:
        if img is not None:
            ok, encoded=cv2.imencode('.png',img)
            if ok: prefix.with_name(prefix.name+suffix).write_bytes(encoded.tobytes())
    print(json.dumps(out,indent=2),flush=True)

if __name__ == '__main__':
    main()
