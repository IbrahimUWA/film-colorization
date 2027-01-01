"""Colorize a black-and-white video with colours that stay the same for each person and object.

    python colorize_consistent.py input.mp4 output.mp4 [--audio none|copy|music.m4a]

How it works
  1. Inspect    frame size, picture area inside black bars, scene cuts, title cards.
  2. References one frame per shot (the middle one) becomes the colour reference of that shot.
                The first shot's reference is coloured by DDColor. Every later reference is first
                coloured from the references already made (CMNET2 reads them from its permanent
                memory), and DDColor is used only for the parts of the picture the memory has
                never seen. So a coat that was brown in shot 1 is brown in shot 20.
  3. Propagate  inside a shot every frame takes its colour from the shot's reference and from the
                frames before it (CMNET2 memory + local attention). No frame is coloured on its
                own, so colours cannot drift or flip inside a shot.
  4. Recombine  the original full-resolution lightness is kept; only colour is added (Lab).
  5. Encode     H.264 through FFmpeg; audio is dropped, copied, or replaced.

Needs a checkout of DDColor and CMNET2 (see README) and an NVIDIA GPU.
"""
import argparse
import gc
import json
import os
import subprocess
import time

import cv2
import numpy as np
import torch

from colorize_video import load_ddcolor, predict_ab, picture_area, find_cuts, is_title_card, ffmpeg_exe
from cmn_engine import Engine

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = HERE                                   # DDColor and cmnet2 are cloned next to this script


def lab_L(grey_u8):
    rgb = np.repeat(grey_u8[:, :, None], 3, axis=2).astype(np.float32) / 255.0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[:, :, 0]


def to_bgr(L, ab):
    return np.clip(cv2.cvtColor(np.dstack([L, ab]), cv2.COLOR_Lab2BGR) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def is_dark_card(grey_u8):
    """Title card that fades in or out: almost all black with a little bright text."""
    return float((grey_u8 < 40).mean()) > 0.85 and 0.003 < float((grey_u8 > 170).mean()) < 0.25


class Seen:
    """Has this part of the picture been seen in an earlier reference? Answered with DINOv3 patch
    features: for every 16 px patch, the best cosine similarity to any patch of any earlier
    reference frame. People and places seen before score about 0.9, new ones about 0.7."""

    def __init__(self, weights_dir):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(weights_dir).cuda().eval()
        self.skip = 1 + (getattr(self.m.config, "num_register_tokens", 0) or 0)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()
        self.bank = []

    @torch.inference_mode()
    def _feats(self, grey_u8):
        h, w = grey_u8.shape
        x = torch.from_numpy(grey_u8).float().cuda().div(255).view(1, 1, h, w).repeat(1, 3, 1, 1)
        t = self.m(pixel_values=(x - self.mean) / self.std).last_hidden_state[0, self.skip:]
        return torch.nn.functional.normalize(t.float(), dim=1), h // 16, w // 16

    def add(self, grey_u8):
        self.bank.append(self._feats(grey_u8)[0])

    def similarity(self, grey_u8):
        t, h, w = self._feats(grey_u8)
        return (t @ torch.cat(self.bank).T).max(dim=1).values.view(h, w).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--ddcolor-repo", default=os.path.join(EXT, "DDColor"))
    ap.add_argument("--cmnet-repo", default=os.path.join(EXT, "cmnet2"))
    ap.add_argument("--model", default="piddnad/ddcolor_modelscope")
    ap.add_argument("--dd-size", type=int, default=512, help="size DDColor sees")
    ap.add_argument("--proc", default="784x560", help="colour working size WxH, multiples of 112")
    ap.add_argument("--no-bank", action="store_true", help="colour every shot's reference independently")
    ap.add_argument("--match-lo", type=float, default=0.55,
                    help="DINOv3 similarity to earlier references below this: use DDColor")
    ap.add_argument("--match-hi", type=float, default=0.72, help="above this: use the colour from memory")
    ap.add_argument("--max-bank", type=int, default=60, help="most references kept in memory")
    ap.add_argument("--saturation", type=float, default=1.0)
    ap.add_argument("--audio", default="none", help="none, copy (from the input), or a path to an audio file")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds, 0 = to the end")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--refs-dir", default="", help="save every reference (memory / DDColor / fused / match) here")
    ap.add_argument("--report", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    PW, PH = [int(v) for v in a.proc.split("x")]
    dev = torch.device("cuda")

    cap = cv2.VideoCapture(a.input)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, y0, x1, y1 = picture_area(cap, total)
    first = int(round(a.start * fps))
    last = total if a.duration <= 0 else min(total, first + int(round(a.duration * fps)))
    pw, ph = x1 - x0, y1 - y0
    print(f"1 inspect: {total} frames, {fps:g} fps, {W}x{H}; picture area {pw}x{ph} at ({x0},{y0}); "
          f"frames {first}-{last - 1}; colour working size {PW}x{PH}", flush=True)

    # pass 1: cuts on a small copy; keep a working-size grey copy of every frame
    t0 = time.time()
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    small, proc, diffs = [], [], [0.0]
    for _ in range(first, last):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        s = cv2.resize(g, (480, 350), interpolation=cv2.INTER_AREA)
        if small:
            diffs.append(float(np.abs(s.astype(np.int16) - small[-1].astype(np.int16)).mean()))
        small.append(s)
        proc.append(cv2.resize(g, (PW, PH), interpolation=cv2.INTER_AREA))
    n = len(proc)
    cuts = find_cuts(np.array(diffs))
    bounds = [0] + cuts + [n]
    shots = [(s, e) for s, e in zip(bounds[:-1], bounds[1:]) if e > s]
    titles = [is_title_card(small[s:e]) or is_dark_card(small[(s + e) // 2]) for s, e in shots]
    del small
    print(f"2 cuts: {len(shots)} shots, {sum(titles)} title cards  ({time.time() - t0:.0f}s)", flush=True)

    # DDColor's own guess for the reference frame of every shot
    t0 = time.time()
    dd = load_ddcolor(a.ddcolor_repo, a.model, dev)
    key_of, dd_ab = {}, {}
    for si, (s, e) in enumerate(shots):
        if titles[si]:
            continue
        k = (s + e) // 2
        key_of[si] = k
        dd_ab[si] = cv2.resize(predict_ab(dd, proc[k], a.dd_size, dev), (PW, PH), interpolation=cv2.INTER_LINEAR)
    del dd
    torch.cuda.empty_cache()
    print(f"3 DDColor: {len(dd_ab)} reference frames  ({time.time() - t0:.0f}s)", flush=True)

    eng = Engine(a.cmnet_repo)
    seen = Seen(os.path.join(a.cmnet_repo, "weights", "dinov3-vitb16"))
    if a.refs_dir:
        os.makedirs(a.refs_dir, exist_ok=True)
    tmp = a.output + ".video.mp4"
    enc = subprocess.Popen(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-crf", str(a.crf), "-preset", "medium",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    t0 = time.time()
    bank = []            # (frame index, L, ab) of every reference made so far
    shot_log = []
    for si, (s, e) in enumerate(shots):
        core = None
        if si in key_of:
            k = key_of[si]
            Lk = lab_L(proc[k])
            fused, from_memory = dd_ab[si], 0.0
            if bank and not a.no_bank:
                # colour this shot's reference from the references already made
                peek = eng.new_core()
                for fi, bl, bab in bank[:-1]:
                    eng.add_reference(peek, bl, bab, frame_idx=fi)
                mem_ab, _ = eng.step(peek, Lk, ref=(bank[-1][1], bank[-1][2]))
                del peek
                gc.collect()
                torch.cuda.empty_cache()
                match = seen.similarity(proc[k])
                conf = np.clip((match - a.match_lo) / (a.match_hi - a.match_lo), 0.0, 1.0)
                conf = conf * conf * (3.0 - 2.0 * conf)
                conf = cv2.GaussianBlur(conf, (0, 0), 1.0)
                conf = cv2.resize(conf, (PW, PH), interpolation=cv2.INTER_CUBIC).clip(0, 1)[:, :, None]
                fused = mem_ab * conf + dd_ab[si] * (1.0 - conf)
                from_memory = float(conf.mean())
                if a.refs_dir:
                    c3 = cv2.cvtColor((conf[:, :, 0] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                    cv2.imwrite(os.path.join(a.refs_dir, f"ref_{first + k:06d}_parts.jpg"),
                                np.hstack([to_bgr(Lk, mem_ab), to_bgr(Lk, dd_ab[si]), c3, to_bgr(Lk, fused)]))
            if a.refs_dir:
                cv2.imwrite(os.path.join(a.refs_dir, f"ref_{first + k:06d}.jpg"), to_bgr(Lk, fused))
            # colour the shot
            core = eng.new_core()
            if not a.no_bank:
                for fi, bl, bab in bank[-a.max_bank:]:
                    eng.add_reference(core, bl, bab, frame_idx=fi)
            bank.append((first + k, Lk, fused))
            seen.add(proc[k])
            shot_log.append({"first": first + s, "last": first + e - 1, "reference": first + k,
                             "from_memory": round(from_memory, 3)})
        for t in range(s, e):
            ok, f = cap.read()
            if core is not None:
                if t == s:
                    ab, _ = eng.step(core, lab_L(proc[t]), ref=(Lk, fused))
                else:
                    ab, _ = eng.step(core, lab_L(proc[t]))
                pic = f[y0:y1, x0:x1].astype(np.float32) / 255.0
                lightness = cv2.cvtColor(pic, cv2.COLOR_BGR2Lab)[:, :, :1]
                ab_full = cv2.resize(ab, (pw, ph), interpolation=cv2.INTER_CUBIC) * a.saturation
                bgr = cv2.cvtColor(np.concatenate([lightness, ab_full], axis=2), cv2.COLOR_Lab2BGR)
                f[y0:y1, x0:x1] = np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)
            enc.stdin.write(f.tobytes())
        del core
        gc.collect()
        torch.cuda.empty_cache()
        if si % 5 == 0 or si == len(shots) - 1 or a.verbose:
            print(f"   shot {si + 1}/{len(shots)}  frame {first + e - 1}  ({time.time() - t0:.0f}s)  "
                  f"GPU now {torch.cuda.memory_allocated() / 2**30:.1f} GB, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            torch.cuda.reset_peak_memory_stats()
    enc.stdin.close()
    enc.wait()
    cap.release()
    dt = time.time() - t0
    print(f"4 colour: {n} frames in {dt:.0f}s ({n / dt:.1f} fps), {len(bank)} references", flush=True)

    if a.audio == "none":
        os.replace(tmp, a.output)
    else:
        src = a.input if a.audio == "copy" else a.audio
        seek = ["-ss", f"{a.start}"] if a.audio == "copy" and a.start else []
        subprocess.check_call([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp, *seek, "-i", src,
                               "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                               "-shortest", a.output])
        os.remove(tmp)
    print(f"5 encode: {a.output}  (audio: {a.audio})", flush=True)
    if a.report:
        json.dump({"frames": n, "fps": fps, "size": [W, H], "picture_area": [x0, y0, x1, y1],
                   "working_size": [PW, PH], "cuts": [c + first for c in cuts], "shots": shot_log,
                   "title_card_shots": int(sum(titles)), "seconds": round(dt, 1),
                   "match_lo": a.match_lo, "match_hi": a.match_hi, "bank": not a.no_bank},
                  open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
