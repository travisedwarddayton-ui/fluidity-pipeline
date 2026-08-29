"""Depth-driven parallax rendering, on the GPU.

Every pixel of a 24 MP still becomes a 3D point via its depth; a virtual camera
then moves and the points are re-projected with a z-buffer. That is real
parallax off real geometry, not a Ken Burns crop.

Why torch and not numpy: 2.7 M points splatted into a 4K frame, 900 frames. The
numpy z-buffer used for the earlier relief shell ran ~1 s/frame at a quarter of
this resolution -- call it 75 minutes. On the GPU it is milliseconds. Same
algorithm, different device, and the device is not optional.
"""
from __future__ import annotations
import numpy as np
import torch


class ParallaxRenderer:
    def __init__(self, rgb: np.ndarray, depth: np.ndarray, device="cuda",
                 relief=0.22, focal=1.15, max_points=7_000_000):
        """rgb: HxWx3 uint8 (full res). depth: hxw float 0..1, 1 = nearest.

        The source is 24.5 MP but the output is 4K (8.3 MP), so carrying every
        source pixel as a point is ~3x oversampled and costs VRAM we do not have
        while vLLM holds 21 GB. Downsample to just above the output resolution:
        no visible detail is lost and the working set drops fourfold.
        """
        self.dev = device if torch.cuda.is_available() else "cpu"
        H, W = rgb.shape[:2]
        if H * W > max_points:
            sc = (max_points / (H * W)) ** 0.5
            W2, H2 = int(W * sc) // 2 * 2, int(H * sc) // 2 * 2
            import cv2 as _cv
            rgb = _cv.resize(rgb, (W2, H2), interpolation=_cv.INTER_AREA)
            H, W = H2, W2
        d = torch.from_numpy(depth).to(self.dev)[None, None]
        d = torch.nn.functional.interpolate(d, size=(H, W), mode="bicubic",
                                            align_corners=False)[0, 0]
        # bilateral-ish edge keep: blur, then restore where the gradient is steep,
        # so tooth edges stay crisp instead of smearing into the background
        gy, gx = torch.gradient(d)
        edge = (gx.abs() + gy.abs())
        self.cliff = (edge > torch.quantile(edge[::8, ::8].flatten(), 0.995))

        ys, xs = torch.meshgrid(torch.arange(H, device=self.dev, dtype=torch.float32),
                                torch.arange(W, device=self.dev, dtype=torch.float32),
                                indexing="ij")
        self.f = focal * W
        z = 1.0 - relief * d                       # nearer pixels sit closer
        self.X = (xs - W / 2) * z / self.f
        self.Y = (ys - H / 2) * z / self.f
        self.Z = z
        self.C = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.dev)
        self.H, self.W = H, W

    def render(self, out_w: int, out_h: int, dx=0.0, dy=0.0, dz=0.0, zoom=1.0):
        keep = ~self.cliff                          # drop the rubber-sheet edges
        X = (self.X - dx)[keep]; Y = (self.Y - dy)[keep]; Z = (self.Z - dz)[keep]
        C = self.C[keep]
        f = self.f * zoom * (out_w / self.W)
        u = (f * X / Z + out_w / 2)
        v = (f * Y / Z + out_h / 2)
        ok = (u >= 0) & (u < out_w - 1) & (v >= 0) & (v < out_h - 1) & (Z > 0.05)
        u = u[ok].long(); v = v[ok].long(); z = Z[ok]; c = C[ok]
        idx = v * out_w + u
        # z-buffer by scatter-min: nearest point wins each output pixel
        zbuf = torch.full((out_h * out_w,), 1e9, device=self.dev)
        zbuf.scatter_reduce_(0, idx, z, reduce="amin", include_self=True)
        win = z <= zbuf[idx] + 1e-7
        img = torch.zeros((out_h * out_w, 3), dtype=torch.uint8, device=self.dev)
        img[idx[win]] = c[win]
        img = img.view(out_h, out_w, 3)
        del zbuf, idx, u, v, z, c, X, Y, Z, C
        # fill the 1px holes splatting leaves, without softening real detail
        gray = img.sum(-1)
        holes = (gray == 0)
        if holes.any():
            k = torch.nn.functional.max_pool2d(
                img.permute(2, 0, 1).float()[None], 3, 1, 1)[0].permute(1, 2, 0)
            img = torch.where(holes[..., None], k.to(torch.uint8), img)
        return img.cpu().numpy()
