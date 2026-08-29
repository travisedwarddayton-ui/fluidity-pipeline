"""The four axes.

Each axis declares a TIER:

  human_trained  a published model fit to human judgements (ResMem, DOVER, Q-Align, ViNet)
  published      a published deterministic method, no weights (spectral-residual saliency)
  proxy          our own deterministic stand-in, pending the real model

The tier is recorded on every score. That matters because of the one property
that makes this defensible:

    A PERCENTILE COMPARISON ONLY NEEDS A *CONSISTENT* RULER, NOT A PERFECT ONE.

An absolute threshold demands a good ruler. Ranking our output against a corpus
measured by the identical code is valid even while an axis is proxy-backed --
what is never valid is comparing against a number someone invented. So the
factory runs today and each axis upgrades in place as weights land.
"""
from __future__ import annotations
import hashlib
import cv2
import numpy as np

from .proxies import _frames, all_proxies


def device():
    """Use the 4090 when it has room. Scoring models are small by design, but
    'small' is not 'free' -- on a corpus of hundreds of clips the difference is
    minutes per sweep. Falls back to CPU when the card is busy so scoring never
    fights the generator for VRAM."""
    import os
    if os.environ.get("REFINERY_DEVICE"):
        return os.environ["REFINERY_DEVICE"]
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        free, _ = torch.cuda.mem_get_info()
        return "cuda" if free > 2 * 1024**3 else "cpu"
    except Exception:
        return "cpu"


class Axis:
    name = "axis"
    tier = "proxy"

    def available(self) -> bool:
        return True

    def score(self, path: str, proxies: dict) -> tuple[float, dict]:
        raise NotImplementedError


# ---------------------------------------------------------------- memorability
class Memorability(Axis):
    """ResMem. Rank correlation 0.679 where human consistency is 0.68, i.e. at
    the human ceiling. Memorability is an intrinsic image property, consistent
    across viewers -- which is why it can be predicted from pixels at all."""
    name, tier = "memorability", "human_trained"
    _m = None

    def available(self) -> bool:
        try:
            import resmem  # noqa: F401
            return True
        except Exception:
            return False

    _dev = None

    def _model(self):
        if Memorability._m is None:
            from resmem import ResMem
            Memorability._dev = device()
            Memorability._m = ResMem(pretrained=True).eval().to(Memorability._dev)
        return Memorability._m

    def score(self, path, proxies):
        import torch
        from PIL import Image
        from resmem import transformer
        m = self._model()
        dev = Memorability._dev
        fs = _frames(path, n=8)
        batch = torch.cat([transformer(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                           .view(-1, 3, 227, 227) for f in fs]).to(dev)
        with torch.no_grad():
            vals = [float(v) for v in m(batch).flatten().cpu()]
        return float(np.mean(vals)), {"per_frame": [round(v, 4) for v in vals],
                                      "min": round(min(vals), 4), "max": round(max(vals), 4),
                                      "device": dev}


# -------------------------------------------------------------------- attention
class Attention(Axis):
    """Saliency entropy. Low entropy => every viewer's eye lands in the same
    place. High entropy => attention scatters and the shot gives the eye nowhere
    to go, which is the documented signature of a scene that fails to engage.

    Uses spectral-residual saliency (Hou & Zhang, CVPR 2007) -- published,
    deterministic, no weights. ViNet-S/ViNet-A (eye-tracking-trained) is the
    drop-in upgrade; the entropy computation downstream is unchanged.
    """
    name, tier = "attention", "published"

    @staticmethod
    def _saliency(bgr):
        g = cv2.cvtColor(cv2.resize(bgr, (128, 72)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        F = np.fft.fft2(g)
        logamp = np.log(np.abs(F) + 1e-8)
        phase = np.angle(F)
        smooth = cv2.blur(logamp, (3, 3))
        sal = np.abs(np.fft.ifft2(np.exp((logamp - smooth) + 1j * phase))) ** 2
        sal = cv2.GaussianBlur(sal, (9, 9), 2.5)
        s = sal - sal.min()
        return s / (s.sum() + 1e-12)

    def score(self, path, proxies):
        fs = _frames(path, n=12)
        ents, peaks = [], []
        for f in fs:
            p = self._saliency(f)
            ents.append(float(-(p * np.log(p + 1e-12)).sum()))
            yx = np.unravel_index(p.argmax(), p.shape)
            peaks.append((round(yx[1] / p.shape[1], 3), round(yx[0] / p.shape[0], 3)))
        hmax = float(np.log(128 * 72))                      # entropy of a flat map
        norm = [1.0 - e / hmax for e in ents]               # 1 = perfectly focused
        drift = float(np.mean([np.hypot(a[0] - b[0], a[1] - b[1])
                               for a, b in zip(peaks[:-1], peaks[1:])])) if len(peaks) > 1 else 0.0
        return float(np.mean(norm)), {
            "entropy_curve": [round(e, 4) for e in ents],
            "focus_curve": [round(n, 4) for n in norm],
            "worst_frame": int(np.argmin(norm)),
            "peak_xy": peaks,
            "peak_drift": round(drift, 4)}


# -------------------------------------------------------------------- technical
class _DoverBacked(Axis):
    """Shared cache: DOVER emits BOTH branches in one forward pass, so the two
    axes must not each pay for it. Keyed on the file so a re-score is free."""
    _cache: dict = {}

    @staticmethod
    def dover_available() -> bool:
        try:
            from . import dover_axis
            return dover_axis.available()
        except Exception:
            return False

    def dover(self, path):
        if path not in _DoverBacked._cache:
            from . import dover_axis
            _DoverBacked._cache[path] = dover_axis.score(path, device())
        return _DoverBacked._cache[path]


class Technical(_DoverBacked):
    """DOVER's Technical Quality Evaluator when available -- distortion,
    compression, blur, SRCC 0.88-0.91 against human MOS. Falls back to a
    deterministic proxy (8x8 blockiness, sharpness, clipping) and SAYS SO via
    the tier, so a mixed corpus is never silently measured two different ways."""
    name, tier = "technical", "proxy"

    @staticmethod
    def _blockiness(g):
        d = np.abs(np.diff(g.astype(np.float32), axis=1))
        on = d[:, 7::8].mean()
        off = np.delete(d, np.s_[7::8], axis=1).mean()
        return float(on / (off + 1e-6))                    # 1.0 == no block structure

    def score(self, path, proxies):
        if self.dover_available():
            d = self.dover(path)
            self.tier = "human_trained"
            return d["technical"], {"z": d["z_technical"], "raw": d["raw_technical"],
                                    "model": "DOVER-TQE", "device": d["device"]}
        self.tier = "proxy"
        fs = _frames(path, n=10)
        gs = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in fs]
        blk = float(np.mean([self._blockiness(g) for g in gs]))
        sharp = proxies["sharpness"]["mean"]
        ex = proxies["exposure"]
        s = (0.45 * float(np.clip(np.log10(max(sharp, 1)) / 3.7, 0, 1))
             + 0.35 * float(np.clip(2.0 - blk, 0, 1))
             + 0.20 * float(np.clip(ex["dynamic_range"], 0, 1)))
        s -= 0.5 * (ex["clipped_black"] + ex["clipped_white"])
        return float(np.clip(s, 0, 1)), {"blockiness": round(blk, 4),
                                         "sharpness": sharp, **ex}


# -------------------------------------------------------------------- aesthetic
class Aesthetic(_DoverBacked):
    """DOVER's Aesthetic Quality Evaluator when available -- composition and
    content preference, trained on human MOS. Falls back to a crude proxy
    (palette concentration, thirds agreement) with the tier recorded."""
    name, tier = "aesthetic", "proxy"

    def score(self, path, proxies):
        if self.dover_available():
            d = self.dover(path)
            self.tier = "human_trained"
            return d["aesthetic"], {"z": d["z_aesthetic"], "raw": d["raw_aesthetic"],
                                    "fused_dover": round(d["overall"], 4),
                                    "model": "DOVER-AQE", "device": d["device"]}
        self.tier = "proxy"
        pal = proxies["palette"]
        fs = _frames(path, n=8)
        thirds = []
        for f in fs:
            p = Attention._saliency(f)
            y, x = np.unravel_index(p.argmax(), p.shape)
            fx, fy = x / p.shape[1], y / p.shape[0]
            d = min(np.hypot(fx - gx, fy - gy) for gx in (1/3, 2/3) for gy in (1/3, 2/3))
            thirds.append(1.0 - min(d / 0.35, 1.0))
        comp = float(np.mean(thirds))
        s = (0.30 * pal["hue_concentration"] + 0.25 * min(pal["saturation"] * 2.2, 1.0)
             + 0.20 * min(pal["value_spread"] * 3.2, 1.0) + 0.25 * comp)
        return float(np.clip(s, 0, 1)), {**pal, "thirds_agreement": round(comp, 4)}


AXES = [Technical(), Aesthetic(), Attention(), Memorability()]


def content_id(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]
