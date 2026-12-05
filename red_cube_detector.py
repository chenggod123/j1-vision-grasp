"""复用已有红块检测函数；不包含相机、串口或机械臂控制代码。

来源及校验值见 detector_provenance.json。
"""

import cv2
import numpy as np


def detect_red(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 150, 55), (12, 255, 255)) | cv2.inRange(hsv, (168, 150, 55), (179, 255, 255))
    b, g, r = (img[:, :, i].astype(np.int16) for i in range(3))
    mask[r - np.maximum(b, g) < 70] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        if area < 140 or w < 10 or h < 10 or not (0.55 <= w / h <= 2.2):
            continue
        moments = cv2.moments(contour)
        if moments['m00']:
            candidates.append({'x': int(moments['m10'] / moments['m00']),
                               'y': int(moments['m01'] / moments['m00']),
                               'box': (x, y, w, h), 'area': area})
    return max(candidates, key=lambda c: c['area']) if candidates else None
