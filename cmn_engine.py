"""Thin wrapper around CMNET2 (ColorMNet with permanent reference memory, DINOv3 backbone).

It exposes the three things the pipeline needs:
  new_core()                  empty memory
  add_reference(core, ...)    put a coloured reference frame in permanent memory
  step(core, L, ref=None)     colour one frame from memory (optionally giving the exemplar that
                              starts a shot)
All images are handled as float32 Lab planes at the processing size: L in 0..100, ab in Lab units.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


class Engine:
    def __init__(self, cmnet_dir, top_k=30, mem_every=5):
        sys.path.insert(0, os.path.join(HERE, "shims"))     # pure-PyTorch correlation sampler
        sys.path.insert(0, cmnet_dir)
        from colormnet.colormnet_render import ColorMNetRender
        from colormnet.inference.inference_core import InferenceCore
        from colormnet.inference import memory_manager
        torch.hub.set_dir(os.path.join(cmnet_dir, "models"))
        self._Core = InferenceCore
        r = ColorMNetRender(vid_length=100000, encode_mode=1, max_memory_frames=1000,
                            reset_on_ref_update=False, top_k=top_k, mem_every=mem_every,
                            project_dir=cmnet_dir, backbone="dinov3")
        self.net, self.config = r.network, r.config
        # record how well each pixel of the current frame matched the memory
        self._mm = memory_manager
        self._orig_sim = memory_manager.get_similarity
        self.last_best = None

        def spy(mk, ms, qk, qe):
            s = self._orig_sim(mk, ms, qk, qe)
            self.last_best = s.max(dim=1).values          # B x HW
            return s
        memory_manager.get_similarity = spy

    def new_core(self):
        core = self._Core(self.net, config=self.config)
        core.set_all_labels([1, 2])
        return core

    @staticmethod
    def planes(L, ab=None):
        """numpy L (H, W) 0..100 and ab (H, W, 2) -> normalised cuda tensors (3,H,W) and (2,H,W)."""
        l = torch.from_numpy(L).float().cuda() / 50.0 - 1.0
        lll = l.unsqueeze(0).repeat(3, 1, 1)
        if ab is None:
            return lll, None
        return lll, torch.from_numpy(ab.transpose(2, 0, 1)).float().cuda() / 110.0

    def add_reference(self, core, L, ab, frame_idx=None):
        lll, abt = self.planes(L, ab)
        core.load_reference(lll, abt, frame_idx=frame_idx)

    @torch.inference_mode()
    def step(self, core, L, ref=None):
        """Colour one frame. ref = (L_ref, ab_ref) starts a shot: it is stored in memory and the
        frame is coloured from it. Returns ab (H, W, 2) in Lab units and a match map (h, w)."""
        lll, _ = self.planes(L)
        if ref is None:
            prob = core.step_AnyExemplar(lll, None, None, None, end=False)
        else:
            rl, rab = self.planes(ref[0], ref[1])
            prob = core.step_AnyExemplar(lll, rl, rab, [1, 2], end=False)
        ab = (prob.float() * 110.0).permute(1, 2, 0).cpu().numpy()
        h16, w16 = L.shape[0] // 16, L.shape[1] // 16
        best = self.last_best
        match = None
        if best is not None and best.shape[-1] == h16 * w16:
            match = best[0].view(h16, w16).float().cpu().numpy()
        return ab, match
