"""Colour steadiness of a colorized video.

    python flicker.py REPORT.json NAME=VIDEO [NAME=VIDEO ...]

For every pair of consecutive frames inside a shot (cuts come from the report of
colorize_consistent.py), the earlier frame is warped onto the later one with optical flow and the
mean absolute change of the Lab a/b channels is measured where the warp is trustworthy.
Lower = steadier colour. Also prints the mean chroma, because a grey video would score a
perfect zero.
"""
import json
import sys

import cv2
import numpy as np

rep = json.load(open(sys.argv[1]))
cuts = set(rep["cuts"])
x0, y0, x1, y1 = rep["picture_area"]
W, H = 480, 350
gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
out = {}
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    cap = cv2.VideoCapture(path)
    prev = None
    vals, chroma, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(f.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        chroma.append(float(np.hypot(lab[:, :, 1], lab[:, :, 2]).mean()))
        if prev is not None and i not in cuts:
            flow = dis.calc(g, prev[0], None)
            mx, my = gx + flow[:, :, 0], gy + flow[:, :, 1]
            ab = cv2.remap(prev[1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            gw = cv2.remap(prev[0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ok_px = np.abs(gw.astype(np.float32) - g.astype(np.float32)) < 12
            if ok_px.mean() > 0.3:
                vals.append(float(np.abs(ab - lab[:, :, 1:])[ok_px].mean()))
        prev = (g, lab[:, :, 1:].copy())
        i += 1
    out[name] = {"frames": i, "flicker_mean": round(float(np.mean(vals)), 3),
                 "flicker_p95": round(float(np.percentile(vals, 95)), 3),
                 "chroma_mean": round(float(np.mean(chroma)), 2)}
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1].replace(".json", "_flicker.json"), "w"), indent=1)
