"""Colorize a black-and-white video with DDColor keyframes and optical-flow propagation.

    python colorize_video.py input.mp4 output.mp4 [--audio none|copy|music.m4a] [--key-every 3]

Steps
  1. Inspect   read size, frame rate and frame count; find the picture area inside black bars.
  2. Cuts      find scene cuts from frame-to-frame differences.
  3. Keyframes colorize every Nth frame, plus the first and last frame of each shot, with DDColor.
  4. Propagate carry colour to the in-between frames with DIS optical flow, blending the two
               nearest keyframes.
  5. Stabilise smooth colour over time along the motion; where motion is too fast to track,
               fall back to a local average.
  6. Recombine keep the original full-resolution lightness and add only the predicted colour
               (Lab colour space), so sharpness is untouched.
  7. Titles    keep title cards neutral black and white.
  8. Encode    H.264 through FFmpeg; audio is dropped, copied, or replaced.

The model only ever sees a small greyscale copy of each keyframe (256 px by default). Colour is a
low-detail signal, so the whole colour pipeline runs at a small working size and is resized onto
the full-resolution lightness at the end.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
def load_ddcolor(ddcolor_repo, model_name, device):
    """DDColor (ConvNeXt-L). Needs a checkout of https://github.com/piddnad/DDColor."""
    sys.path.insert(0, ddcolor_repo)
    from huggingface_hub import PyTorchModelHubMixin
    from ddcolor import DDColor

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    return DDColorHF.from_pretrained(model_name).to(device).eval()


@torch.inference_mode()
def predict_ab(model, grey_u8, input_size, device):
    """Greyscale frame (H, W) uint8 -> predicted Lab a/b at input_size x input_size, float32."""
    g = cv2.resize(grey_u8, (input_size, input_size), interpolation=cv2.INTER_AREA)
    rgb = np.repeat(g[:, :, None], 3, axis=2).astype(np.float32) / 255.0
    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[:, :, :1]
    grey_lab = np.concatenate([lightness, np.zeros_like(lightness), np.zeros_like(lightness)], axis=2)
    grey_rgb = cv2.cvtColor(grey_lab, cv2.COLOR_LAB2RGB)
    x = torch.from_numpy(grey_rgb.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    return model(x)[0].float().cpu().numpy().transpose(1, 2, 0)


# ---------------------------------------------------------------------------------------------
# steps 1 and 2: inspect, scene cuts
# ---------------------------------------------------------------------------------------------
def picture_area(cap, n_frames, samples=40, thr=12):
    """Bounding box (x0, y0, x1, y1) of the picture inside black bars."""
    acc = None
    for i in np.linspace(0, n_frames - 1, samples).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        acc = g if acc is None else np.maximum(acc, g)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cols = np.where(acc.max(axis=0) > thr)[0]
    rows = np.where(acc.max(axis=1) > thr)[0]
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    x0 += x0 % 2
    y0 += y0 % 2
    x1 -= (x1 - x0) % 2
    y1 -= (y1 - y0) % 2
    return x0, y0, x1, y1


def find_cuts(diffs, k=2.0, add=15.0, window=12):
    """A cut is a frame whose difference from the previous one stands far above its neighbours'
    (k times the local median plus a margin), and is the largest within two frames either side."""
    cuts = []
    n = len(diffs)
    for i in range(1, n):
        local = np.concatenate([diffs[max(1, i - window):i], diffs[i + 1:i + window + 1]])
        base = np.median(local) if len(local) else 0.0
        if diffs[i] > k * base + add and diffs[i] == diffs[max(1, i - 2):i + 3].max():
            cuts.append(i)
    return cuts


def is_title_card(greys):
    """Title cards: mostly near-black with a little bright text, and almost no motion."""
    mid = greys[len(greys) // 2].astype(np.float32)
    dark = float((mid < 40).mean())
    bright = float((mid > 170).mean())
    still = float(np.abs(greys[-1].astype(np.float32) - greys[0].astype(np.float32)).mean())
    return dark > 0.70 and 0.003 < bright < 0.25 and still < 6.0


# ---------------------------------------------------------------------------------------------
# steps 4 and 5: propagate and stabilise
# ---------------------------------------------------------------------------------------------
class Flow:
    def __init__(self, w, h):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.gx, self.gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def warp_from(self, grey_t, grey_src, ab_src):
        """Bring ab_src (colour of another frame) onto frame t. Returns warped colour and the
        brightness mismatch after warping, which says where the motion could not be tracked."""
        flow = self.dis.calc(grey_t, grey_src, None)
        mx, my = self.gx + flow[:, :, 0], self.gy + flow[:, :, 1]
        ab = cv2.remap(ab_src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = cv2.remap(grey_src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err = cv2.GaussianBlur(np.abs(g.astype(np.float32) - grey_t.astype(np.float32)), (0, 0), 2.0)
        return ab, err


def colorize_shot(greys, keys, key_ab, flow, sigma=14.0, smooth=0.5):
    """greys: list of working-size grey frames of one shot. keys: sorted keyframe indices.
    key_ab: {index: ab}. Returns one ab map per frame."""
    n = len(greys)
    out = [None] * n
    untracked = 0.0
    for a, b in zip(keys[:-1], keys[1:]):
        out[a], out[b] = key_ab[a], key_ab[b]
        for t in range(a + 1, b):
            ab0, e0 = flow.warp_from(greys[t], greys[a], key_ab[a])
            ab1, e1 = flow.warp_from(greys[t], greys[b], key_ab[b])
            w0 = (b - t) / (b - a) * np.exp(-e0 / sigma) + 1e-4
            w1 = (t - a) / (b - a) * np.exp(-e1 / sigma) + 1e-4
            ab = (ab0 * w0[:, :, None] + ab1 * w1[:, :, None]) / (w0 + w1)[:, :, None]
            # too fast to track: use a local average of the two keyframes' colour instead
            lost = np.clip((np.minimum(e0, e1) - 2.0 * sigma) / sigma, 0.0, 1.0)[:, :, None]
            if lost.max() > 0:
                mean_ab = cv2.GaussianBlur((key_ab[a] + key_ab[b]) * 0.5, (0, 0), 9.0)
                ab = ab * (1.0 - lost) + mean_ab * lost
                untracked += float(lost.mean())
            out[t] = ab
    if len(keys) == 1:
        out[keys[0]] = key_ab[keys[0]]
    # temporal smoothing along the motion, forwards then backwards
    for order in (() if smooth <= 0 else (range(1, n), range(n - 2, -1, -1))):
        for t in order:
            prev = t - 1 if order.step == 1 else t + 1
            ab_p, e = flow.warp_from(greys[t], greys[prev], out[prev])
            w = (smooth * np.exp(-e / sigma))[:, :, None]
            out[t] = out[t] * (1.0 - w) + ab_p * w
    return out, untracked


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--ddcolor-repo", default=os.path.join(HERE, "DDColor"))
    ap.add_argument("--model", default="piddnad/ddcolor_modelscope")
    ap.add_argument("--input-size", type=int, default=256, help="size the model sees; 256 gave the calmer palette")
    ap.add_argument("--key-every", type=int, default=3)
    ap.add_argument("--work-width", type=int, default=480, help="width of the colour working copy")
    ap.add_argument("--smooth", type=float, default=0.5, help="temporal smoothing strength, 0 = off")
    ap.add_argument("--saturation", type=float, default=1.0)
    ap.add_argument("--audio", default="none", help="none, copy (from the input), or a path to an audio file")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds, 0 = to the end")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--report", default="", help="write a json report (cuts, keyframes, timings) here")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    device = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = picture_area(cap, total)
    first = int(round(a.start * fps))
    last = total if a.duration <= 0 else min(total, first + int(round(a.duration * fps)))
    pw, ph = x1 - x0, y1 - y0
    ww = a.work_width
    wh = int(round(ph * ww / pw / 2)) * 2
    print(f"1 inspect: {total} frames, {fps:g} fps, {W}x{H}; picture area {pw}x{ph} at ({x0},{y0}); "
          f"frames {first}-{last - 1}; device {device}", flush=True)

    # pass 1: working-size grey copy of every frame, frame differences, scene cuts
    t0 = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    greys, diffs = [], [0.0]
    for _ in range(first, last):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.resize(cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (ww, wh), interpolation=cv2.INTER_AREA)
        if greys:
            diffs.append(float(np.abs(g.astype(np.int16) - greys[-1].astype(np.int16)).mean()))
        greys.append(g)
    n = len(greys)
    cuts = find_cuts(np.array(diffs))
    bounds = [0] + cuts + [n]
    shots = [(s, e) for s, e in zip(bounds[:-1], bounds[1:]) if e > s]
    print(f"2 cuts: {len(cuts)} scene cuts, {len(shots)} shots  ({time.time() - t0:.0f}s)", flush=True)

    # pass 2: keyframes through the model
    t0 = time.time()
    model = load_ddcolor(a.ddcolor_repo, a.model, device)
    plan = []
    n_keys = 0
    for s, e in shots:
        title = is_title_card(greys[s:e])
        keys = [] if title else sorted(set(list(range(s, e, a.key_every)) + [e - 1]))
        plan.append((s, e, title, keys))
        n_keys += len(keys)
    key_ab = {}
    for s, e, title, keys in plan:
        for k in keys:
            ab = predict_ab(model, greys[k], a.input_size, device)
            key_ab[k] = cv2.resize(ab, (ww, wh), interpolation=cv2.INTER_LINEAR)
    t_model = time.time() - t0
    n_titles = sum(1 for p in plan if p[2])
    print(f"3 keyframes: {n_keys} of {n} frames colorized by the model, {n_titles} title-card shots left "
          f"black and white  ({t_model:.0f}s, {t_model / max(n_keys, 1):.2f}s each)", flush=True)

    # pass 3: propagate + stabilise per shot, recombine with full-resolution lightness, encode
    t0 = time.time()
    tmp = a.output + ".video.mp4"
    enc = subprocess.Popen(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-crf", str(a.crf), "-preset", "medium",
         "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    flow = Flow(ww, wh)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    untracked = 0.0
    for s, e, title, keys in plan:
        if title:
            abs_ = [np.zeros((wh, ww, 2), np.float32)] * (e - s)
        else:
            abs_, u = colorize_shot(greys[s:e], [k - s for k in keys], {k - s: key_ab[k] for k in keys}, flow,
                                    smooth=a.smooth)
            untracked += u
        for ab in abs_:
            ok, f = cap.read()
            pic = f[y0:y1, x0:x1].astype(np.float32) / 255.0
            lightness = cv2.cvtColor(pic, cv2.COLOR_BGR2Lab)[:, :, :1]
            ab_full = cv2.resize(ab, (pw, ph), interpolation=cv2.INTER_CUBIC) * a.saturation
            bgr = cv2.cvtColor(np.concatenate([lightness, ab_full], axis=2), cv2.COLOR_Lab2BGR)
            f[y0:y1, x0:x1] = np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)
            enc.stdin.write(f.tobytes())
        for k in keys:
            key_ab.pop(k, None)
    enc.stdin.close()
    enc.wait()
    cap.release()
    print(f"4-7 propagate, stabilise, recombine: {n - n_keys} frames coloured by optical flow  "
          f"({time.time() - t0:.0f}s)", flush=True)

    # audio
    if a.audio == "none":
        os.replace(tmp, a.output)
    else:
        src = a.input if a.audio == "copy" else a.audio
        seek = ["-ss", f"{a.start}"] if a.audio == "copy" and a.start else []
        subprocess.check_call([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp, *seek, "-i", src,
                               "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                               "-shortest", a.output])
        os.remove(tmp)
    print(f"8 encode: {a.output}  (audio: {a.audio})", flush=True)

    if a.report:
        json.dump({"frames": n, "fps": fps, "size": [W, H], "picture_area": [x0, y0, x1, y1],
                   "cuts": [c + first for c in cuts], "shots": len(shots), "title_card_shots": n_titles,
                   "keyframes": n_keys, "flow_frames": n - n_keys, "model_seconds": round(t_model, 1),
                   "frame_diffs": [round(d, 2) for d in diffs], "device": str(device),
                   "input_size": a.input_size, "key_every": a.key_every},
                  open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
