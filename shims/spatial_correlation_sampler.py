"""Pure-PyTorch stand-in for the compiled Pytorch-Correlation-extension.

ColorMNet only uses SpatialCorrelationSampler with kernel_size=1, stride=1, padding=0, so the
operation reduces to: for every offset (i, j) in a patch_size x patch_size window,
    out[n, i, j, y, x] = sum_c a[n, c, y, x] * b[n, c, y + (i - r) * d, x + (j - r) * d]
with zeros outside the image. This needs no compiler, which matters on Windows.
"""
import torch
import torch.nn.functional as F


class SpatialCorrelationSampler(torch.nn.Module):
    def __init__(self, kernel_size=1, patch_size=1, stride=1, padding=0, dilation=1, dilation_patch=1):
        super().__init__()
        if kernel_size != 1 or stride != 1 or padding != 0 or dilation != 1:
            raise NotImplementedError("only kernel_size=1, stride=1, padding=0, dilation=1 is supported")
        self.patch = patch_size
        self.d = dilation_patch

    def forward(self, a, b):
        n, c, h, w = a.shape
        p, d = self.patch, self.d
        r = (p - 1) // 2 * d
        bp = F.pad(b, (r, r, r, r))
        out = a.new_empty((n, p, p, h, w))
        for i in range(p):
            # one row of offsets at a time keeps peak memory at p x the feature map
            rows = torch.stack([bp[:, :, i * d:i * d + h, j * d:j * d + w] for j in range(p)], dim=1)
            out[:, i] = (a.unsqueeze(1) * rows).sum(dim=2)
        return out
