"""Happy New Year 2027 — Generative River Fireworks Show.

Faithful Python recreation of the leo.code.art `2027.py` animation:
  - Countdown rocket ascent (`3, 2, 1`) with glowing ASCII-glyph fuse trail
  - Giant opening champagne-gold chrysanthemum with cyan/violet flower pistil
  - Twinkling silver-tip strobe halo and lingering glitter ring
  - Multi-act choreographed bouquet of fireworks (crimson, teal, cobalt,
    violet, amber, silver, and grand-finale golden brocade crowns)
  - Procedural skyscraper skyline, multi-arch illuminated bridge, starfield
  - Animated perspective-rippled river reflection, multi-scale optical bloom,
    and ACES-inspired filmic exposure

Optional audio via Windows built-in MCI (`music.mp3` starting at `1:14`).
Requires numpy, opencv-python, and Pillow (no extra audio libraries).

Usage:
    python 2027.py                          # Live real-time window + music (1:14)
    python 2027.py --hd                     # Native 1080x980 window
    python 2027.py --scale 0.8              # Custom render scale
    python 2027.py --no-music               # Run without audio
    python 2027.py --music-start 74         # Start music at custom second
    python 2027.py --export out.mp4         # Export full loop as MP4 (video only)
    python 2027.py --preview-frames ./out   # Render keyframe PNGs + benchmark
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Logical canvas & show timing constants
# ---------------------------------------------------------------------------

WIDTH = 1080
HEIGHT = 980
CENTER = (540, 376)
WATER_Y = 804
BRIDGE_DECK_Y = 748
LAUNCH_X = 540
LAUNCH_Y = 782

BREAK = 3.30          # Countdown + ascent duration (seconds)
LOOP_DURATION = 17.80 # Seamless full-show loop duration (seconds)

DEFAULT_SCALE = 0.70  # 756x686 for smooth real-time playback on desktop
DEFAULT_FUSE_CHARS = "|!:.+'"
DEFAULT_MUSIC_FILE = "music.mp3"
MUSIC_START = 74.0    # 1:14 in seconds

# ---------------------------------------------------------------------------
# Color palettes (HDR linear-ish RGB tuples)
# ---------------------------------------------------------------------------

RGB = Tuple[float, float, float]


def rgb(r: int, g: int, b: int, gain: float = 1.0) -> RGB:
    """Convert sRGB 0..255 tuple into approximate linear HDR RGB."""
    return (
        ((r / 255.0) ** 2.2) * gain,
        ((g / 255.0) ** 2.2) * gain,
        ((b / 255.0) ** 2.2) * gain,
    )


def mix_rgb(a: RGB, b: RGB, t: float) -> RGB:
    """Linearly interpolate two RGB tuples."""
    u = 1.0 - t
    return (a[0] * u + b[0] * t, a[1] * u + b[1] * t, a[2] * u + b[2] * t)


# Signature palettes observed across the show's acts
PALETTE_CHAMPAGNE = (rgb(255, 250, 232, 1.35), rgb(245, 224, 178, 1.05), rgb(210, 170, 108, 0.85))
PALETTE_SILVER = (rgb(255, 255, 255, 1.40), rgb(225, 234, 248, 1.10), rgb(180, 196, 220, 0.85))
PALETTE_GOLD = (rgb(255, 246, 210, 1.40), rgb(255, 206, 118, 1.15), rgb(214, 146, 62, 0.85))
PALETTE_BROCADE = (rgb(255, 240, 192, 1.38), rgb(238, 186, 98, 1.12), rgb(176, 116, 48, 0.82))
PALETTE_CRIMSON = (rgb(255, 210, 218, 1.35), rgb(255, 76, 106, 1.25), rgb(198, 32, 68, 0.95))
PALETTE_RUBY = (rgb(255, 196, 206, 1.30), rgb(246, 62, 92, 1.20), rgb(170, 22, 54, 0.90))
PALETTE_CORAL = (rgb(255, 218, 198, 1.30), rgb(255, 114, 96, 1.15), rgb(212, 58, 48, 0.85))
PALETTE_AMBER = (rgb(255, 238, 196, 1.35), rgb(255, 162, 72, 1.20), rgb(206, 92, 28, 0.88))
PALETTE_TEAL = (rgb(220, 255, 255, 1.38), rgb(64, 236, 232, 1.22), rgb(24, 152, 172, 0.92))
PALETTE_CYAN = (rgb(232, 252, 255, 1.42), rgb(96, 224, 255, 1.25), rgb(44, 148, 216, 0.95))
PALETTE_EMERALD = (rgb(222, 255, 244, 1.30), rgb(68, 232, 188, 1.18), rgb(22, 156, 126, 0.88))
PALETTE_COBALT = (rgb(232, 242, 255, 1.45), rgb(92, 138, 255, 1.30), rgb(52, 82, 218, 0.98))
PALETTE_VIOLET = (rgb(248, 224, 255, 1.38), rgb(198, 92, 255, 1.25), rgb(124, 42, 198, 0.95))
PALETTE_MAGENTA = (rgb(255, 220, 246, 1.35), rgb(238, 88, 184, 1.22), rgb(164, 34, 120, 0.92))


# ---------------------------------------------------------------------------
# Ascent & flame curves (matching public API in video / prompt)
# ---------------------------------------------------------------------------

def ascent(center: Tuple[float, float], duration: float) -> Callable[[float], Tuple[float, float]]:
    """Return a path evaluator mapping time t in [0, duration] to (x, y).

    Launches from behind the center arch of the bridge up to `center` with
    smooth upward deceleration and subtle aerodynamic sway.
    """
    cx, cy = float(center[0]), float(center[1])
    dur = max(float(duration), 1e-6)
    start_x = cx
    start_y = float(LAUNCH_Y)

    def path(t: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, t / dur))
        # Fast initial launch that gracefully slows near apex
        eased = 1.0 - (1.0 - u) ** 1.72
        sway = math.sin(u * math.pi * 2.2) * 3.8 * (1.0 - u) * math.sin(u * math.pi)
        x = start_x + (cx - start_x) * u + sway
        y = start_y + (cy - start_y) * eased
        return (x, y)

    return path


def flame(progress: float) -> float:
    """Return normalized ignition/flame heat for rocket ascent progress [0, 1]."""
    u = max(0.0, min(1.0, float(progress)))
    pulse = 0.90 + 0.10 * math.sin(u * 48.0)
    ramp = 0.65 + 0.35 * (1.0 - abs(u - 0.72))
    tail = 1.0 - 0.25 * max(0.0, (u - 0.90) / 0.10)
    return max(0.25, min(1.25, ramp * pulse * tail))


# ---------------------------------------------------------------------------
# Shell specification & precomputed 3D particle geometry
# ---------------------------------------------------------------------------

@dataclass
class Shell:
    """A single aerial firework shell in the bouquet."""

    time: float
    life: float
    x: float
    y: float
    radius: float
    kind: str
    palette: Tuple[RGB, RGB, RGB]
    rays: int = 160
    seed: int = 1
    crackle: float = 0.25
    gravity: float = 42.0
    drag: float = 2.05
    trail_steps: int = 10
    trail_span: float = 0.26
    core_palette: Optional[Tuple[RGB, RGB, RGB]] = None
    core_ratio: float = 0.0
    twinkle: float = 0.35
    width_gain: float = 1.0
    intensity: float = 1.0
    _geom: Optional[Dict[str, np.ndarray]] = field(default=None, init=False, repr=False)

    @property
    def delay(self) -> float:
        """Alias relative to BREAK for compatibility with the satellite API."""
        return self.time - BREAK

    def geometry(self) -> Dict[str, np.ndarray]:
        """Lazily generate and cache deterministic 3D ray directions and noise."""
        if self._geom is not None:
            return self._geom

        rng = np.random.default_rng(self.seed)
        n = self.rays

        # Golden-angle Fibonacci sphere for even, photographic 3D distribution
        idx = np.arange(n, dtype=np.float32)
        golden = np.pi * (3.0 - math.sqrt(5.0))
        if self.kind == "ring":
            theta = (idx / max(n, 1)) * 2.0 * np.pi + rng.normal(0.0, 0.03, n)
            tilt_x = rng.uniform(-0.35, 0.35)
            tilt_y = rng.uniform(0.28, 0.72)
            dx = np.cos(theta)
            dy = np.sin(theta) * tilt_y + np.cos(theta) * tilt_x * 0.2
            dz = np.sin(theta) * math.sqrt(max(0.0, 1.0 - tilt_y * tilt_y))
        else:
            z = 1.0 - (2.0 * (idx + 0.5) / max(n, 1))
            r_xy = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
            phi = golden * idx + rng.normal(0.0, 0.14, n)
            dx = r_xy * np.cos(phi)
            dy = r_xy * np.sin(phi)
            dz = z

        # Jitter ray angles slightly so shells feel organic, never CAD-rigid
        dx = dx + rng.normal(0.0, 0.045, n)
        dy = dy + rng.normal(0.0, 0.045, n)
        dz = dz + rng.normal(0.0, 0.045, n)
        norm = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-6
        dx, dy, dz = dx / norm, dy / norm, dz / norm

        # Speed variation creates multi-layered radial depth
        if self.kind in ("chrysanthemum", "brocade"):
            speed = rng.uniform(0.86, 1.06, n)
        elif self.kind == "willow":
            speed = rng.uniform(0.72, 1.08, n)
        elif self.kind == "peony":
            speed = rng.uniform(0.68, 1.04, n)
        elif self.kind == "strobe":
            speed = rng.uniform(0.76, 1.08, n)
        else:
            speed = rng.uniform(0.80, 1.06, n)

        # Depth bias keeps front rays slightly brighter than far-hemisphere rays
        depth_gain = (0.72 + 0.34 * np.clip(dz * 0.5 + 0.5, 0.0, 1.0)).astype(np.float32)

        # Subtle per-ray brightness, twinkle phase, and crackle mask
        bright = rng.uniform(0.74, 1.24, n).astype(np.float32) * depth_gain
        phase = rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32)
        freq = rng.uniform(11.0, 24.0, n).astype(np.float32)
        color_mix = rng.uniform(0.0, 1.0, n).astype(np.float32)
        life_var = rng.uniform(0.78, 1.12, n).astype(np.float32)
        is_crackle = (rng.random(n) < self.crackle).astype(np.float32)

        # Droop multiplier varies slightly per star so trails look feathery
        grav_var = rng.uniform(0.82, 1.20, n).astype(np.float32)

        # Optional secondary inner pistil shell for layered bursts
        if self.core_palette is not None and self.core_ratio > 0.0:
            n_core = max(48, n // 3)
            ic = np.arange(n_core, dtype=np.float32)
            zc = 1.0 - (2.0 * (ic + 0.5) / n_core)
            rc = np.sqrt(np.clip(1.0 - zc * zc, 0.0, 1.0))
            phic = golden * ic + rng.normal(0.0, 0.16, n_core)
            cdx = rc * np.cos(phic)
            cdy = rc * np.sin(phic)
            cdz = zc
            cspeed = rng.uniform(0.82, 1.04, n_core) * self.core_ratio
            cphase = rng.uniform(0.0, 2.0 * np.pi, n_core)
            cbright = rng.uniform(0.82, 1.22, n_core) * (0.76 + 0.30 * np.clip(cdz * 0.5 + 0.5, 0.0, 1.0))
        else:
            cdx = cdy = cdz = cspeed = cphase = cbright = np.empty(0, dtype=np.float32)

        self._geom = {
            "dx": dx.astype(np.float32),
            "dy": dy.astype(np.float32),
            "dz": dz.astype(np.float32),
            "speed": speed.astype(np.float32),
            "bright": bright.astype(np.float32),
            "phase": phase.astype(np.float32),
            "freq": freq.astype(np.float32),
            "color_mix": color_mix.astype(np.float32),
            "life_var": life_var.astype(np.float32),
            "is_crackle": is_crackle.astype(np.float32),
            "grav_var": grav_var.astype(np.float32),
            "cdx": cdx.astype(np.float32),
            "cdy": cdy.astype(np.float32),
            "cdz": cdz.astype(np.float32),
            "cspeed": cspeed.astype(np.float32),
            "cphase": cphase.astype(np.float32),
            "cbright": cbright.astype(np.float32),
        }
        return self._geom


def build_bouquet() -> List[Shell]:
    """Build the full choreographed bouquet matching the video's 6 acts."""
    shells: List[Shell] = []

    # ------------------------------------------------------------------
    # Act 2 — Crimson, Rose, Amber & Champagne-Silver (t = 5.2 .. 7.8)
    # ------------------------------------------------------------------
    shells.extend([
        Shell(
            time=5.12, life=2.35, x=518, y=276, radius=186,
            kind="chrysanthemum", palette=PALETTE_CRIMSON,
            rays=280, seed=201, crackle=0.30, gravity=34.0, drag=2.15,
            trail_steps=11, trail_span=0.28,
            core_palette=PALETTE_RUBY, core_ratio=0.48, intensity=1.18,
        ),
        Shell(
            time=5.26, life=2.05, x=142, y=432, radius=104,
            kind="peony", palette=PALETTE_CHAMPAGNE,
            rays=175, seed=202, crackle=0.35, gravity=32.0, drag=2.25,
            trail_steps=9, trail_span=0.24, intensity=1.08,
        ),
        Shell(
            time=5.20, life=2.25, x=884, y=418, radius=146,
            kind="chrysanthemum", palette=PALETTE_CHAMPAGNE,
            rays=230, seed=203, crackle=0.32, gravity=36.0, drag=2.12,
            trail_steps=10, trail_span=0.27, intensity=1.12,
        ),
        Shell(
            time=5.48, life=2.10, x=148, y=206, radius=98,
            kind="peony", palette=PALETTE_CORAL,
            rays=155, seed=204, crackle=0.28, gravity=30.0, drag=2.20,
            trail_steps=9, trail_span=0.24, intensity=1.05,
        ),
        Shell(
            time=5.62, life=2.15, x=914, y=196, radius=116,
            kind="chrysanthemum", palette=PALETTE_AMBER,
            rays=185, seed=205, crackle=0.34, gravity=38.0, drag=2.12,
            trail_steps=10, trail_span=0.27, intensity=1.08,
        ),
        Shell(
            time=5.82, life=2.20, x=538, y=462, radius=132,
            kind="willow", palette=PALETTE_GOLD,
            rays=195, seed=206, crackle=0.42, gravity=52.0, drag=1.95,
            trail_steps=12, trail_span=0.34, intensity=1.06,
        ),
    ])

    # ------------------------------------------------------------------
    # Act 3 — Teal, Turquoise, Icy-Cyan & Gold Willows (t = 7.1 .. 9.9)
    # ------------------------------------------------------------------
    shells.extend([
        Shell(
            time=7.02, life=2.45, x=812, y=248, radius=182,
            kind="chrysanthemum", palette=PALETTE_TEAL,
            rays=285, seed=301, crackle=0.38, gravity=34.0, drag=2.10,
            trail_steps=11, trail_span=0.29,
            core_palette=PALETTE_SILVER, core_ratio=0.42, intensity=1.22,
        ),
        Shell(
            time=7.18, life=2.35, x=346, y=224, radius=160,
            kind="chrysanthemum", palette=PALETTE_CYAN,
            rays=255, seed=302, crackle=0.35, gravity=34.0, drag=2.12,
            trail_steps=11, trail_span=0.28,
            core_palette=PALETTE_TEAL, core_ratio=0.45, intensity=1.18,
        ),
        Shell(
            time=7.34, life=2.10, x=156, y=432, radius=128,
            kind="chrysanthemum", palette=PALETTE_EMERALD,
            rays=205, seed=303, crackle=0.30, gravity=36.0, drag=2.14,
            trail_steps=10, trail_span=0.26, intensity=1.10,
        ),
        Shell(
            time=7.52, life=2.15, x=916, y=458, radius=118,
            kind="peony", palette=PALETTE_CHAMPAGNE,
            rays=190, seed=304, crackle=0.42, gravity=38.0, drag=2.15,
            trail_steps=9, trail_span=0.25, intensity=1.12,
        ),
        Shell(
            time=7.64, life=2.25, x=456, y=482, radius=138,
            kind="willow", palette=PALETTE_GOLD,
            rays=210, seed=305, crackle=0.46, gravity=50.0, drag=1.96,
            trail_steps=12, trail_span=0.33, intensity=1.08,
        ),
        Shell(
            time=7.84, life=2.20, x=872, y=472, radius=126,
            kind="willow", palette=PALETTE_CHAMPAGNE,
            rays=195, seed=306, crackle=0.42, gravity=48.0, drag=1.98,
            trail_steps=11, trail_span=0.31, intensity=1.10,
        ),
    ])

    # ------------------------------------------------------------------
    # Act 4 — Royal Cobalt Blue, Violet-Purple & Silver (t = 9.0 .. 11.8)
    # ------------------------------------------------------------------
    shells.extend([
        Shell(
            time=8.98, life=2.55, x=506, y=268, radius=196,
            kind="chrysanthemum", palette=PALETTE_COBALT,
            rays=310, seed=401, crackle=0.38, gravity=34.0, drag=2.08,
            trail_steps=12, trail_span=0.30,
            core_palette=PALETTE_SILVER, core_ratio=0.48, intensity=1.26,
        ),
        Shell(
            time=9.14, life=2.25, x=156, y=206, radius=134,
            kind="chrysanthemum", palette=PALETTE_VIOLET,
            rays=215, seed=402, crackle=0.34, gravity=32.0, drag=2.14,
            trail_steps=10, trail_span=0.27, intensity=1.16,
        ),
        Shell(
            time=9.24, life=2.30, x=914, y=236, radius=138,
            kind="chrysanthemum", palette=PALETTE_MAGENTA,
            rays=220, seed=403, crackle=0.32, gravity=34.0, drag=2.12,
            trail_steps=10, trail_span=0.27, intensity=1.14,
        ),
        Shell(
            time=9.48, life=2.18, x=176, y=428, radius=132,
            kind="willow", palette=PALETTE_GOLD,
            rays=195, seed=404, crackle=0.38, gravity=48.0, drag=1.98,
            trail_steps=11, trail_span=0.31, intensity=1.10,
        ),
        Shell(
            time=9.60, life=2.20, x=882, y=442, radius=136,
            kind="willow", palette=PALETTE_CHAMPAGNE,
            rays=205, seed=405, crackle=0.40, gravity=48.0, drag=1.98,
            trail_steps=11, trail_span=0.31, intensity=1.12,
        ),
        Shell(
            time=9.92, life=2.20, x=528, y=496, radius=128,
            kind="peony", palette=PALETTE_SILVER,
            rays=225, seed=406, crackle=0.48, gravity=34.0, drag=2.18,
            trail_steps=10, trail_span=0.25, intensity=1.18,
        ),
    ])

    # ------------------------------------------------------------------
    # Act 5 — Ruby Red, Amber-Gold & Silver (t = 11.0 .. 13.7)
    # ------------------------------------------------------------------
    shells.extend([
        Shell(
            time=10.94, life=2.35, x=212, y=224, radius=156,
            kind="chrysanthemum", palette=PALETTE_RUBY,
            rays=245, seed=501, crackle=0.34, gravity=36.0, drag=2.10,
            trail_steps=11, trail_span=0.28,
            core_palette=PALETTE_CORAL, core_ratio=0.44, intensity=1.20,
        ),
        Shell(
            time=11.08, life=2.40, x=572, y=206, radius=164,
            kind="brocade", palette=PALETTE_AMBER,
            rays=255, seed=502, crackle=0.42, gravity=46.0, drag=1.98,
            trail_steps=12, trail_span=0.32, intensity=1.18,
        ),
        Shell(
            time=11.24, life=2.35, x=868, y=296, radius=158,
            kind="chrysanthemum", palette=PALETTE_CRIMSON,
            rays=248, seed=503, crackle=0.32, gravity=38.0, drag=2.10,
            trail_steps=11, trail_span=0.28,
            core_palette=PALETTE_SILVER, core_ratio=0.40, intensity=1.18,
        ),
        Shell(
            time=11.58, life=2.15, x=204, y=456, radius=128,
            kind="peony", palette=PALETTE_SILVER,
            rays=205, seed=504, crackle=0.44, gravity=36.0, drag=2.14,
            trail_steps=10, trail_span=0.26, intensity=1.14,
        ),
        Shell(
            time=11.78, life=2.25, x=614, y=492, radius=144,
            kind="chrysanthemum", palette=PALETTE_CHAMPAGNE,
            rays=230, seed=505, crackle=0.40, gravity=42.0, drag=2.04,
            trail_steps=11, trail_span=0.29, intensity=1.16,
        ),
    ])

    # ------------------------------------------------------------------
    # Act 6 — Grand Finale Golden Brocade Curtain + Red Flanks (12.9..17.8)
    # ------------------------------------------------------------------
    shells.extend([
        Shell(
            time=12.86, life=4.20, x=506, y=252, radius=212,
            kind="brocade", palette=PALETTE_CHAMPAGNE,
            rays=320, seed=601, crackle=0.55, gravity=58.0, drag=1.82,
            trail_steps=14, trail_span=0.42,
            core_palette=PALETTE_GOLD, core_ratio=0.46, intensity=1.28,
        ),
        Shell(
            time=13.06, life=4.00, x=178, y=322, radius=178,
            kind="brocade", palette=PALETTE_GOLD,
            rays=265, seed=602, crackle=0.50, gravity=56.0, drag=1.86,
            trail_steps=13, trail_span=0.40, intensity=1.20,
        ),
        Shell(
            time=13.18, life=3.95, x=896, y=266, radius=186,
            kind="brocade", palette=PALETTE_BROCADE,
            rays=275, seed=603, crackle=0.52, gravity=56.0, drag=1.85,
            trail_steps=13, trail_span=0.40, intensity=1.22,
        ),
        Shell(
            time=13.48, life=3.65, x=308, y=220, radius=172,
            kind="willow", palette=PALETTE_GOLD,
            rays=245, seed=604, crackle=0.48, gravity=62.0, drag=1.80,
            trail_steps=13, trail_span=0.42, intensity=1.18,
        ),
        Shell(
            time=13.56, life=3.65, x=708, y=224, radius=176,
            kind="willow", palette=PALETTE_CHAMPAGNE,
            rays=250, seed=605, crackle=0.50, gravity=62.0, drag=1.80,
            trail_steps=13, trail_span=0.42, intensity=1.20,
        ),
        Shell(
            time=13.78, life=3.15, x=212, y=476, radius=138,
            kind="chrysanthemum", palette=PALETTE_CRIMSON,
            rays=215, seed=606, crackle=0.38, gravity=44.0, drag=2.04,
            trail_steps=11, trail_span=0.30, intensity=1.16,
        ),
        Shell(
            time=13.86, life=3.15, x=882, y=456, radius=146,
            kind="chrysanthemum", palette=PALETTE_RUBY,
            rays=225, seed=607, crackle=0.38, gravity=44.0, drag=2.04,
            trail_steps=11, trail_span=0.30, intensity=1.18,
        ),
        Shell(
            time=14.08, life=3.35, x=418, y=312, radius=182,
            kind="brocade", palette=PALETTE_GOLD,
            rays=260, seed=608, crackle=0.56, gravity=64.0, drag=1.78,
            trail_steps=13, trail_span=0.42, intensity=1.22,
        ),
        Shell(
            time=14.16, life=3.30, x=654, y=314, radius=182,
            kind="brocade", palette=PALETTE_CHAMPAGNE,
            rays=260, seed=609, crackle=0.56, gravity=64.0, drag=1.78,
            trail_steps=13, trail_span=0.42, intensity=1.22,
        ),
        Shell(
            time=14.34, life=3.15, x=132, y=244, radius=154,
            kind="willow", palette=PALETTE_BROCADE,
            rays=225, seed=610, crackle=0.50, gravity=64.0, drag=1.80,
            trail_steps=12, trail_span=0.40, intensity=1.14,
        ),
        Shell(
            time=14.42, life=3.10, x=946, y=248, radius=158,
            kind="willow", palette=PALETTE_GOLD,
            rays=225, seed=611, crackle=0.50, gravity=64.0, drag=1.80,
            trail_steps=12, trail_span=0.40, intensity=1.16,
        ),
        Shell(
            time=14.52, life=3.05, x=540, y=448, radius=166,
            kind="brocade", palette=PALETTE_CHAMPAGNE,
            rays=245, seed=612, crackle=0.58, gravity=60.0, drag=1.84,
            trail_steps=13, trail_span=0.38, intensity=1.22,
        ),
    ])

    return shells


bouquet: List[Shell] = build_bouquet()
satellites: List[Shell] = bouquet  # Alias matching user prompt snippet


# ---------------------------------------------------------------------------
# Font helpers & precomputed static scene assets
# ---------------------------------------------------------------------------

def _load_font(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try common Windows/cross-platform fonts and fall back cleanly."""
    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    for name in candidates:
        for path in (name, os.path.join(win_fonts, name)):
            if os.path.isfile(path):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking: float,
    x: float,
    y: float,
    fill: object,
) -> None:
    """Draw text with uniform extra letter spacing (tracking)."""
    if tracking <= 0.01:
        draw.text((x, y), text, font=font, fill=fill)
        return
    cursor = x
    for ch in text:
        draw.text((cursor, y), ch, font=font, fill=fill)
        try:
            adv = font.getlength(ch)
        except AttributeError:
            bb = draw.textbbox((0, 0), ch, font=font)
            adv = float(bb[2] - bb[0])
        cursor += adv + tracking


def _measure_tracked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking: float,
) -> Tuple[float, float, float, float]:
    """Return (width, height, x_offset, y_offset) for tracked text."""
    if not text:
        return (0.0, 0.0, 0.0, 0.0)
    if tracking <= 0.01:
        bb = draw.textbbox((0, 0), text, font=font)
        return (float(bb[2] - bb[0]), float(bb[3] - bb[1]), float(bb[0]), float(bb[1]))
    total_w = 0.0
    min_y = 1e6
    max_y = -1e6
    for i, ch in enumerate(text):
        bb = draw.textbbox((0, 0), ch, font=font)
        min_y = min(min_y, bb[1])
        max_y = max(max_y, bb[3])
        try:
            adv = font.getlength(ch)
        except AttributeError:
            adv = float(bb[2] - bb[0])
        total_w += adv + (tracking if i < len(text) - 1 else 0.0)
    return (total_w, max_y - min_y, 0.0, min_y)


def _make_text_overlay(
    text: str,
    font_size: int,
    scale: float,
    bold: bool = True,
    tracking: float = 0.0,
    num_glints: int = 0,
    seed: int = 2027,
) -> Dict[str, object]:
    """Pre-render a padded ROI with metallic gradient, multi-scale glow, and edge glints."""
    if bold:
        names = ("segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf")
    else:
        names = ("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
    font = _load_font(names, font_size)

    tmp = Image.new("L", (8, 8), 0)
    tdraw = ImageDraw.Draw(tmp)
    tw, th, bx, by = _measure_tracked_text(tdraw, text, font, tracking)

    # Generous padding prevents clipping during elastic zoom-in, float, and outer glow
    pad_x = max(28, int(round(tw * 0.24 + 34 * scale)))
    pad_y = max(26, int(round(th * 0.85 + 28 * scale)))
    rw = max(64, int(math.ceil(tw + pad_x * 2)))
    rh = max(48, int(math.ceil(th + pad_y * 2)))
    tx = (rw - tw) * 0.5 - bx
    ty = (rh - th) * 0.5 - by

    alpha_img = Image.new("L", (rw, rh), 0)
    adraw = ImageDraw.Draw(alpha_img)
    _draw_tracked_text(adraw, text, font, tracking, tx, ty, fill=255)

    halo_r = max(2.2, 5.2 * scale)
    tight_r = max(1.6, 3.6 * scale)
    wide_r = max(5.5, 13.0 * scale)

    shadow_arr = np.asarray(alpha_img.filter(ImageFilter.GaussianBlur(radius=halo_r)), dtype=np.float32) / 255.0
    glow_tight = np.asarray(alpha_img.filter(ImageFilter.GaussianBlur(radius=tight_r)), dtype=np.float32) / 255.0
    glow_wide = np.asarray(alpha_img.filter(ImageFilter.GaussianBlur(radius=wide_r)), dtype=np.float32) / 255.0
    alpha_arr = np.asarray(alpha_img, dtype=np.float32) / 255.0

    # Pack 4 layers into one contiguous array for a single fast cv2.warpAffine call
    layers = np.stack([alpha_arr, shadow_arr, glow_tight, glow_wide], axis=-1).astype(np.float32)

    # Vertical metallic diamond-white -> warm pearl-champagne gold gradient across glyph height
    yy = np.arange(rh, dtype=np.float32)
    gy0 = (rh - th) * 0.5
    gy_norm = np.clip((yy - gy0) / max(th, 1.0), 0.0, 1.0)[:, None]
    top_col = np.array([1.00, 0.995, 0.975], dtype=np.float32)
    mid_col = np.array([1.00, 0.965, 0.875], dtype=np.float32)
    bot_col = np.array([0.99, 0.865, 0.625], dtype=np.float32)
    grad_row = np.where(
        gy_norm < 0.52,
        top_col + (mid_col - top_col) * (gy_norm / 0.52),
        mid_col + (bot_col - mid_col) * ((gy_norm - 0.52) / 0.48),
    ).astype(np.float32)
    base_rgb = np.repeat(grad_row[:, None, :], rw, axis=1)

    # Normalized coordinates for silky diagonal light-sweep shimmer
    ux = np.linspace(0.0, 1.0, rw, dtype=np.float32)[None, :]
    uy = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None]

    # Sample bright diamond star-glint anchors along real stroke pixels of the title
    glint_pts: List[Tuple[float, float, float, float]] = []
    if num_glints > 0:
        ys, xs = np.where(alpha_arr > 0.52)
        if xs.size >= num_glints:
            rng = np.random.default_rng(seed)
            # Spread anchors horizontally across the entire greeting
            order = np.argsort(xs)
            buckets = np.array_split(order, num_glints)
            for b_idx, bucket in enumerate(buckets):
                if bucket.size == 0:
                    continue
                pick = int(bucket[rng.integers(0, bucket.size)])
                glint_pts.append((
                    float(xs[pick]),
                    float(ys[pick]),
                    float(rng.uniform(0.0, 2.0 * math.pi)),
                    float(rng.uniform(3.2, 6.2) + (b_idx % 3) * 0.6),
                ))

    return {
        "layers": layers,
        "rw": rw,
        "rh": rh,
        "base_rgb": base_rgb,
        "ux": ux,
        "uy": uy,
        "glint_pts": glint_pts,
    }


def _build_glyph_atlas(chars: str, size: int) -> Dict[str, np.ndarray]:
    """Pre-render small monospace glyph masks for the glowing fuse trail."""
    font = _load_font(("consolab.ttf", "consola.ttf", "courbd.ttf", "cour.ttf"), max(9, size))
    atlas: Dict[str, np.ndarray] = {}
    for ch in set(chars):
        img = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), ch, font=font)
        gw = bbox[2] - bbox[0]
        gh = bbox[3] - bbox[1]
        draw.text(((size - gw) / 2.0 - bbox[0], (size - gh) / 2.0 - bbox[1]), ch, font=font, fill=255)
        atlas[ch] = np.asarray(img, dtype=np.float32) / 255.0
    return atlas


class _SceneAssets:
    """Resolution-scaled static background, skyline, bridge, ripples, text."""

    def __init__(self, scale: float) -> None:
        self.scale = float(scale)
        self.w = max(320, int(round(WIDTH * self.scale)))
        self.h = max(280, int(round(HEIGHT * self.scale)))
        self.water_y = int(round(WATER_Y * self.scale))
        self.deck_y = int(round(BRIDGE_DECK_Y * self.scale))
        self.cx = int(round(CENTER[0] * self.scale))
        self.cy = int(round(CENTER[1] * self.scale))

        # Build sky gradient + stars + skyline + bridge
        self.sky_base = self._build_sky_gradient()
        self.stars_x, self.stars_y, self.stars_b, self.stars_p, self.stars_tint = self._build_stars()
        self.static_scene, self.twinkle_idx, self.twinkle_rgb, self.twinkle_phase = self._build_city_and_bridge()

        # Precompute animated water reflection coordinate grids
        self.water_h = self.h - self.water_y
        wy, wx = np.mgrid[0:self.water_h, 0:self.w].astype(np.float32)
        depth = wy / max(float(self.water_h - 1), 1.0)
        self.water_wx = wx
        self.water_depth = depth
        # Source row compresses the full sky + fireworks into the river band
        # so colorful bursts visibly ripple across the water below the bridge.
        y_frac = np.linspace(0.0, 1.0, self.water_h, dtype=np.float32)[:, None]
        # Top ~22% mirrors bridge + skyline cleanly; lower ~78% sweeps across y=140..deck
        sky_top = 130.0 * self.scale
        span = float(self.water_y - 1) - sky_top
        src_y = float(self.water_y - 1) - span * (y_frac ** 0.78)
        self.water_src_y = np.broadcast_to(
            np.clip(src_y, 0.0, float(self.water_y - 1)), (self.water_h, self.w)
        ).astype(np.float32).copy()
        # Rich reflective river tint fading gently near the bottom edge
        atten = (0.95 - 0.36 * (depth ** 1.15)) * (0.92 + 0.08 * np.sin(wy * 0.65))
        self.water_tint = np.stack([
            atten * 0.96,
            atten * 0.94,
            atten * 1.04,
        ], axis=-1).astype(np.float32)

        # Precompute combined ACES-filmic + sRGB gamma LUT indexed by sqrt(HDR / 5.0).
        # Taking sqrt before quantizing preserves smooth shadow gradations with zero banding.
        hdr_max = 5.0
        lut_s = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        lin = (lut_s * lut_s) * hdr_max * 1.16
        aces = (lin * (2.51 * lin + 0.03)) / (lin * (2.43 * lin + 0.59) + 0.14)
        self.hdr_lut_scale = 255.0 / math.sqrt(hdr_max)
        self.tone_lut = np.clip(np.power(np.clip(aces, 0.0, 1.0), 1.0 / 2.2) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

        # Precompute opening chrysanthemum geometry
        self.opening = self._build_opening_geometry()

        # Pre-rendered glyph sprites for the rising fuse
        self.glyph_size = max(11, int(round(17 * self.scale)))
        self.glyphs = _build_glyph_atlas(DEFAULT_FUSE_CHARS + "*", self.glyph_size)

        # Pre-rendered animated countdown + greeting overlays (tight padded ROIs)
        title_size = max(22, int(round(42 * self.scale)))
        count_size = max(26, int(round(48 * self.scale)))
        self.text_overlays: Dict[str, Dict[str, object]] = {
            "3": _make_text_overlay("3", count_size, self.scale, bold=True, seed=203),
            "2": _make_text_overlay("2", count_size, self.scale, bold=True, seed=202),
            "1": _make_text_overlay("1", count_size, self.scale, bold=True, seed=201),
            "title": _make_text_overlay(
                "Mutlu Yıllar 2027",
                title_size,
                self.scale,
                bold=False,
                tracking=1.8 * self.scale,
                num_glints=14,
                seed=2027,
            ),
        }

        # Precompute downsampled bloom shapes
        self.w2, self.h2 = max(1, self.w // 2), max(1, self.h // 2)
        self.w4, self.h4 = max(1, self.w // 4), max(1, self.h // 4)

    def _build_sky_gradient(self) -> np.ndarray:
        """Create deep night-sky HDR gradient with faint horizon haze."""
        y = np.linspace(0.0, 1.0, self.water_y, dtype=np.float32)[:, None]
        # Deep cinematic black-navy overhead warming very subtly near skyline
        r = 0.0002 + 0.0012 * (y ** 3.4)
        g = 0.0004 + 0.0016 * (y ** 3.1)
        b = 0.0010 + 0.0032 * (y ** 2.6)
        row = np.stack([r, g, b], axis=-1)
        return np.repeat(row, self.w, axis=1).astype(np.float32)

    def _build_stars(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate crisp faint background stars above the skyline."""
        rng = np.random.default_rng(2027)
        count = 290
        sx = rng.integers(0, self.w, size=count)
        max_y = int(round(650 * self.scale))
        sy = rng.integers(0, max(10, max_y), size=count)
        bright = (rng.random(count) ** 2.6 * 0.65 + 0.08).astype(np.float32)
        phase = rng.uniform(0.0, 2.0 * np.pi, count).astype(np.float32)
        # Cool white, subtle blue, and occasional warm pinpoint stars
        tint = np.ones((count, 3), dtype=np.float32)
        for i in range(count):
            roll = rng.random()
            if roll < 0.25:
                tint[i] = (0.82, 0.90, 1.05)
            elif roll < 0.42:
                tint[i] = (1.05, 0.96, 0.84)
        return sx, sy, bright, phase, tint

    def _build_city_and_bridge(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Procedurally construct the skyscraper skyline and illuminated arch bridge."""
        canvas = np.zeros((self.water_y, self.w, 3), dtype=np.float32)
        rng = np.random.default_rng(1927)
        s = self.scale

        twinkle_x: List[int] = []
        twinkle_y: List[int] = []
        twinkle_c: List[RGB] = []
        twinkle_p: List[float] = []

        # --- Skyline towers behind the bridge ---
        buildings: List[Tuple[float, float, float]] = []
        x_cursor = -8.0
        while x_cursor < WIDTH + 12.0:
            bw = float(rng.uniform(18.0, 44.0))
            # Taller skyscraper cluster on left, open center, medium-tall right
            cx_norm = (x_cursor + bw * 0.5) / WIDTH
            if cx_norm < 0.26:
                top_y = float(rng.uniform(575.0, 695.0))
            elif cx_norm < 0.72:
                top_y = float(rng.uniform(652.0, 728.0))
            else:
                top_y = float(rng.uniform(602.0, 706.0))
            buildings.append((x_cursor, bw, top_y))
            x_cursor += bw * float(rng.uniform(0.76, 1.02))

        # Add signature tall landmark tower with spire on left (x ~ 132)
        buildings.append((116.0, 32.0, 566.0))
        # Subtle tall pair on far right (x ~ 930)
        buildings.append((918.0, 36.0, 588.0))

        for bx, bw, top_y in buildings:
            x0 = max(0, int(round(bx * s)))
            x1 = min(self.w, int(round((bx + bw) * s)))
            y0 = max(0, int(round(top_y * s)))
            y1 = self.water_y
            if x1 <= x0 or y1 <= y0:
                continue

            # Dark silhouette body so warm windows pop cleanly against the night
            body_tint = float(rng.uniform(0.0005, 0.0019))
            canvas[y0:y1, x0:x1, 0] = body_tint * 0.85
            canvas[y0:y1, x0:x1, 1] = body_tint * 0.95
            canvas[y0:y1, x0:x1, 2] = body_tint * 1.45

            # Very faint skyline rim edge across roof
            canvas[y0:min(y0 + 1, y1), x0:x1] += np.array([0.012, 0.014, 0.022], dtype=np.float32)

            # Crisp window grid
            step_x = max(2, int(round(rng.uniform(4.2, 6.2) * s)))
            step_y = max(3, int(round(rng.uniform(5.2, 7.6) * s)))
            lit_prob = float(rng.uniform(0.24, 0.56))
            for wy in range(y0 + 2, min(self.deck_y + int(10 * s), y1 - 2), step_y):
                row_prob = lit_prob * float(rng.uniform(0.65, 1.35))
                for wx in range(x0 + 1, x1 - 1, step_x):
                    if rng.random() > row_prob:
                        continue
                    c_roll = rng.random()
                    gain = float(rng.uniform(0.28, 0.88))
                    if c_roll < 0.54:
                        col = rgb(255, 224, 152, gain)
                    elif c_roll < 0.78:
                        col = rgb(255, 244, 218, gain * 0.95)
                    elif c_roll < 0.92:
                        col = rgb(198, 228, 255, gain * 0.78)
                    else:
                        col = rgb(255, 182, 108, gain * 0.92)
                    px1 = min(self.w, wx + max(1, int(round(1.6 * s))))
                    py1 = min(self.water_y, wy + max(1, int(round(1.8 * s))))
                    canvas[wy:py1, wx:px1, 0] += col[0]
                    canvas[wy:py1, wx:px1, 1] += col[1]
                    canvas[wy:py1, wx:px1, 2] += col[2]
                    if rng.random() < 0.08:
                        twinkle_x.append(wx)
                        twinkle_y.append(wy)
                        twinkle_c.append(col)
                        twinkle_p.append(float(rng.uniform(0.0, 2.0 * np.pi)))

        # Landmark spire antenna + red aviation beacon at x ~ 132
        spire_x = int(round(132 * s))
        spire_top = int(round(532 * s))
        spire_base = int(round(568 * s))
        if 0 <= spire_x < self.w:
            canvas[spire_top:spire_base, spire_x, :] += np.array([0.08, 0.09, 0.12], dtype=np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    xx = spire_x + dx
                    yy = spire_top + dy
                    if 0 <= xx < self.w and 0 <= yy < self.water_y:
                        w = 1.0 if (dx == 0 and dy == 0) else 0.35
                        canvas[yy, xx] += np.array([1.25 * w, 0.12 * w, 0.10 * w], dtype=np.float32)

        # Distant shoreline city lights sitting just below deck near horizon
        shore_y0 = int(round(766 * s))
        shore_y1 = self.water_y - 1
        for _ in range(260):
            lx = int(rng.integers(0, self.w))
            ly = int(rng.integers(shore_y0, max(shore_y0 + 1, shore_y1)))
            gain = float(rng.uniform(0.25, 0.85))
            if rng.random() < 0.65:
                col = rgb(255, 224, 150, gain)
            elif rng.random() < 0.85:
                col = rgb(255, 248, 225, gain)
            else:
                col = rgb(180, 220, 255, gain * 0.8)
            canvas[ly, lx] += np.array(col, dtype=np.float32)

        # --- Symmetrical Multi-Arch Illuminated Bridge ---
        piers_logical = (120.0, 400.0, 680.0, 960.0)
        deck_top = int(round(744 * s))
        deck_bot = int(round(753 * s))
        arch_base_y = float(WATER_Y - 5) * s
        arch_crown_y = float(BRIDGE_DECK_Y + 6) * s

        # Clear a crisp dark band for the bridge deck silhouette
        canvas[deck_top:deck_bot, :, :] = canvas[deck_top:deck_bot, :, :] * 0.25 + np.array([0.025, 0.024, 0.028])

        # Continuous warm deck trim lines (subtle so lamp beads stand out)
        for row_y, gain in ((deck_top, 0.28), (deck_bot - 1, 0.22)):
            if 0 <= row_y < self.water_y:
                canvas[row_y, :, 0] += 0.95 * gain
                canvas[row_y, :, 1] += 0.80 * gain
                canvas[row_y, :, 2] += 0.52 * gain

        # Streetlamp beads spaced evenly along the bridge deck
        lamp_step = 16.0
        lx = 6.0
        while lx < WIDTH:
            px = int(round(lx * s))
            py = deck_top - 1
            if 1 <= px < self.w - 1 and 1 <= py < self.water_y - 1:
                canvas[py, px] += np.array([2.2, 1.85, 1.25], dtype=np.float32)
                canvas[py, px - 1] += np.array([0.65, 0.52, 0.34], dtype=np.float32)
                canvas[py, px + 1] += np.array([0.65, 0.52, 0.34], dtype=np.float32)
                canvas[py - 1, px] += np.array([0.58, 0.46, 0.30], dtype=np.float32)
                canvas[py + 1, px] += np.array([0.52, 0.42, 0.26], dtype=np.float32)
            lx += lamp_step

        # Suspension / arch spans (3 full + 2 partial edge spans)
        spans = [(-160.0, 120.0), (120.0, 400.0), (400.0, 680.0), (680.0, 960.0), (960.0, 1240.0)]
        for x_start, x_end in spans:
            span_w = x_end - x_start
            mid = (x_start + x_end) * 0.5
            half = span_w * 0.5
            samples = 280
            us = np.linspace(-1.0, 1.0, samples, dtype=np.float32)
            xs_log = mid + us * half
            # Graceful parabolic arch kissing the underside of the deck at center
            ys = arch_crown_y + (arch_base_y - arch_crown_y) * (np.abs(us) ** 2.15)
            for i in range(samples):
                px = int(round(xs_log[i] * s))
                py = int(round(ys[i]))
                if 0 <= px < self.w and 0 <= py < self.water_y:
                    # Arch girder + warm golden inner glow
                    canvas[py, px] += np.array([0.58, 0.47, 0.30], dtype=np.float32)
                    if py + 1 < self.water_y:
                        canvas[py + 1, px] += np.array([0.28, 0.22, 0.14], dtype=np.float32)
                    if py - 1 >= 0:
                        canvas[py - 1, px] += np.array([0.22, 0.18, 0.11], dtype=np.float32)

            # Vertical spandrel struts & delicate arch lamps
            strut_x = x_start + 14.0
            while strut_x < x_end - 10.0:
                u = (strut_x - mid) / half
                if -0.96 <= u <= 0.96 and 0.0 <= strut_x <= WIDTH:
                    px = int(round(strut_x * s))
                    ay = int(round(arch_crown_y + (arch_base_y - arch_crown_y) * (abs(u) ** 2.15)))
                    if 0 <= px < self.w and deck_bot < ay < self.water_y:
                        canvas[deck_bot:ay, px] += np.array([0.075, 0.068, 0.058], dtype=np.float32)
                    if 0 <= px < self.w and 0 <= ay < self.water_y:
                        canvas[ay, px] += np.array([0.85, 0.68, 0.42], dtype=np.float32)
                strut_x += 18.0

        # Bridge piers rising slightly above deck with soft accent beacons
        for pier_x in piers_logical:
            px = int(round(pier_x * s))
            half_pw = max(2, int(round(4.0 * s)))
            x0 = max(0, px - half_pw)
            x1 = min(self.w, px + half_pw + 1)
            pier_top = int(round(730 * s))
            canvas[pier_top:self.water_y, x0:x1] *= 0.35
            canvas[pier_top:self.water_y, x0:x1] += np.array([0.05, 0.048, 0.045], dtype=np.float32)
            # Pier warm uplight & small top beacon
            if 0 <= px < self.w and pier_top + 2 < self.water_y:
                canvas[pier_top:pier_top + 2, px] += np.array([1.25, 1.05, 0.72], dtype=np.float32)
                canvas[self.water_y - 3:self.water_y, x0:x1] += np.array([0.38, 0.30, 0.18], dtype=np.float32)

        # Crisp shoreline waterline highlight
        canvas[self.water_y - 1, :, :] += np.array([0.14, 0.12, 0.09], dtype=np.float32)

        t_idx = (np.array(twinkle_y, dtype=np.int32) * self.w + np.array(twinkle_x, dtype=np.int32))
        t_rgb = np.array(twinkle_c, dtype=np.float32) if twinkle_c else np.empty((0, 3), dtype=np.float32)
        t_phase = np.array(twinkle_p, dtype=np.float32)
        return canvas, t_idx, t_rgb, t_phase

    def _build_opening_geometry(self) -> Dict[str, np.ndarray]:
        """Precompute the hero opening chrysanthemum, inner cyan/violet flower, and silver tips."""
        rng = np.random.default_rng(202701)

        # 1) Dense champagne-gold/silver outer chrysanthemum (560 radial streams)
        n_outer = 560
        idx = np.arange(n_outer, dtype=np.float32)
        golden = np.pi * (3.0 - math.sqrt(5.0))
        z = 1.0 - (2.0 * (idx + 0.5) / n_outer)
        r_xy = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
        phi = golden * idx + rng.normal(0.0, 0.08, n_outer)
        dx = (r_xy * np.cos(phi)).astype(np.float32)
        dy = (r_xy * np.sin(phi)).astype(np.float32)
        dz = z.astype(np.float32)
        speed = rng.uniform(0.84, 1.07, n_outer).astype(np.float32)
        bright = rng.uniform(0.75, 1.28, n_outer).astype(np.float32) * (0.72 + 0.36 * (dz * 0.5 + 0.5))
        phase = rng.uniform(0.0, 2.0 * np.pi, n_outer).astype(np.float32)
        color_mix = rng.uniform(0.0, 1.0, n_outer).astype(np.float32)

        # 2) Iconic alternating cyan-blue & violet-purple flower-petal pistil
        n_petals = 12
        rays_per_petal = 26
        pdx_l, pdy_l, pspeed_l, pcol_l, pbright_l = [], [], [], [], []
        cyan_col = np.array(rgb(76, 214, 255, 1.55), dtype=np.float32)
        violet_col = np.array(rgb(196, 86, 255, 1.55), dtype=np.float32)
        for p in range(n_petals):
            base_ang = (p / n_petals) * 2.0 * np.pi + 0.14
            is_cyan = (p % 2 == 0)
            base_col = cyan_col if is_cyan else violet_col
            for r in range(rays_per_petal):
                ang_off = rng.normal(0.0, 0.085)
                ang = base_ang + ang_off
                radial = rng.uniform(0.28, 1.0)
                # Tapered petal envelope
                env = math.exp(-((ang_off / 0.095) ** 2))
                pdx_l.append(math.cos(ang))
                pdy_l.append(math.sin(ang))
                pspeed_l.append(radial * (0.62 + 0.38 * env))
                pcol_l.append(base_col)
                pbright_l.append(rng.uniform(0.80, 1.30) * (0.70 + 0.35 * env))

        # 3) Twinkling silver-white outer tips & crackling glitter halo
        n_tips = 440
        idx_t = np.arange(n_tips, dtype=np.float32)
        zt = 1.0 - (2.0 * (idx_t + 0.5) / n_tips)
        rt = np.sqrt(np.clip(1.0 - zt * zt, 0.0, 1.0))
        phit = golden * idx_t + rng.normal(0.0, 0.12, n_tips)
        tdx = (rt * np.cos(phit)).astype(np.float32)
        tdy = (rt * np.sin(phit)).astype(np.float32)
        tdz = zt.astype(np.float32)
        tspeed = rng.uniform(0.76, 1.12, n_tips).astype(np.float32)
        tphase = rng.uniform(0.0, 2.0 * np.pi, n_tips).astype(np.float32)
        tfreq = rng.uniform(14.0, 28.0, n_tips).astype(np.float32)
        tdrop = rng.uniform(0.75, 1.25, n_tips).astype(np.float32)

        return {
            "dx": dx, "dy": dy, "dz": dz,
            "speed": speed, "bright": bright, "phase": phase, "color_mix": color_mix,
            "pdx": np.array(pdx_l, dtype=np.float32),
            "pdy": np.array(pdy_l, dtype=np.float32),
            "pspeed": np.array(pspeed_l, dtype=np.float32),
            "pcol": np.array(pcol_l, dtype=np.float32),
            "pbright": np.array(pbright_l, dtype=np.float32),
            "tdx": tdx, "tdy": tdy, "tdz": tdz,
            "tspeed": tspeed, "tphase": tphase, "tfreq": tfreq, "tdrop": tdrop,
        }


_ASSET_CACHE: Dict[float, _SceneAssets] = {}
_ACTIVE_SCALE: float = DEFAULT_SCALE


def get_assets(scale: Optional[float] = None) -> _SceneAssets:
    """Return cached resolution-dependent assets for the given render scale."""
    sc = round(float(_ACTIVE_SCALE if scale is None else scale), 3)
    if sc not in _ASSET_CACHE:
        _ASSET_CACHE[sc] = _SceneAssets(sc)
    return _ASSET_CACHE[sc]


# ---------------------------------------------------------------------------
# RiverSky (NightSky) — Main HDR generative renderer
# ---------------------------------------------------------------------------

class RiverSky:
    """HDR canvas representing the night sky, bridge, city, bursts, and river."""

    def __init__(self, t: float, scale: Optional[float] = None) -> None:
        self.t = float(t)
        self.assets = get_assets(scale)
        self.scale = self.assets.scale
        self.w = self.assets.w
        self.h = self.assets.h
        self.water_y = self.assets.water_y
        self.hdr = np.zeros((self.h, self.w, 3), dtype=np.float32)
        self.city_lights()

    # -- Fast vectorized pixel / star-cross splatting --

    def _splat_points(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
    ) -> None:
        """Accumulate floating-point coordinates into the sky buffer via np.add.at."""
        if xs.size == 0:
            return
        xi = np.rint(xs).astype(np.int32)
        yi = np.rint(ys).astype(np.int32)
        mask = (xi >= 0) & (xi < self.w) & (yi >= 0) & (yi < self.water_y)
        if not np.any(mask):
            return
        idx = yi[mask] * self.w + xi[mask]
        flat = self.hdr[:self.water_y].reshape(-1, 3)
        np.add.at(flat[:, 0], idx, r[mask])
        np.add.at(flat[:, 1], idx, g[mask])
        np.add.at(flat[:, 2], idx, b[mask])

    def _splat_stars(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        wing: float = 0.38,
    ) -> None:
        """Accumulate crisp 5-pixel '+' star crosses for sparkling ray tips."""
        if xs.size == 0:
            return
        xi = np.rint(xs).astype(np.int32)
        yi = np.rint(ys).astype(np.int32)
        mask = (xi >= 1) & (xi < self.w - 1) & (yi >= 1) & (yi < self.water_y - 1)
        if not np.any(mask):
            return
        rv, gv, bv = r[mask], g[mask], b[mask]
        w = self.w
        flat = self.hdr[:self.water_y].reshape(-1, 3)
        center_idx = yi[mask] * w + xi[mask]
        np.add.at(flat[:, 0], center_idx, rv)
        np.add.at(flat[:, 1], center_idx, gv)
        np.add.at(flat[:, 2], center_idx, bv)

        rw, gw, bw = rv * wing, gv * wing, bv * wing
        for off in (-1, 1, -w, w):
            oidx = center_idx + off
            np.add.at(flat[:, 0], oidx, rw)
            np.add.at(flat[:, 1], oidx, gw)
            np.add.at(flat[:, 2], oidx, bw)

    def _add_glow(self, cx: float, cy: float, radius: float, color: RGB, power: float = 2.0) -> None:
        """Add a seamless radial glow patch that tapers strictly to zero at `radius`."""
        rad = max(2, int(round(radius)))
        x0 = max(0, int(round(cx)) - rad)
        x1 = min(self.w, int(round(cx)) + rad + 1)
        y0 = max(0, int(round(cy)) - rad)
        y1 = min(self.water_y, int(round(cy)) + rad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / max(float(rad * rad), 1.0)
        window = np.clip(1.0 - d2, 0.0, 1.0)
        falloff = np.exp(-d2 * power * 2.8) * (window * window)
        self.hdr[y0:y1, x0:x1, 0] += falloff * color[0]
        self.hdr[y0:y1, x0:x1, 1] += falloff * color[1]
        self.hdr[y0:y1, x0:x1, 2] += falloff * color[2]

    def _stamp_glyph(self, ch: str, cx: float, cy: float, color: RGB, gain: float = 1.0) -> None:
        """Additive-stamp a pre-rendered ASCII spark glyph centered at (cx, cy)."""
        sprite = self.assets.glyphs.get(ch)
        if sprite is None:
            return
        sh, sw = sprite.shape
        x0 = int(round(cx - sw * 0.5))
        y0 = int(round(cy - sh * 0.5))
        x1 = x0 + sw
        y1 = y0 + sh
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(self.w, x1), min(self.water_y, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        sub = sprite[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] * gain
        self.hdr[cy0:cy1, cx0:cx1, 0] += sub * color[0]
        self.hdr[cy0:cy1, cx0:cx1, 1] += sub * color[1]
        self.hdr[cy0:cy1, cx0:cx1, 2] += sub * color[2]

    # -- Public scene layers matching video & prompt API --

    def city_lights(self) -> None:
        """Composite night sky gradient, twinkling stars, skyline, and lit bridge."""
        a = self.assets
        sky = self.hdr[:self.water_y]
        np.copyto(sky, a.sky_base)

        # Twinkling stars
        tw = 0.68 + 0.32 * np.sin(self.t * 2.1 + a.stars_p)
        sb = a.stars_b * tw
        sky[a.stars_y, a.stars_x, 0] += sb * a.stars_tint[:, 0]
        sky[a.stars_y, a.stars_x, 1] += sb * a.stars_tint[:, 1]
        sky[a.stars_y, a.stars_x, 2] += sb * a.stars_tint[:, 2]

        # Static city skyline + illuminated bridge
        sky += a.static_scene

        # Subtle alive shimmer on a subset of skyscraper windows
        if a.twinkle_idx.size > 0:
            mod = 0.35 + 0.35 * np.sin(self.t * 1.45 + a.twinkle_phase)
            flat = sky.reshape(-1, 3)
            flat[a.twinkle_idx, 0] += a.twinkle_rgb[:, 0] * mod
            flat[a.twinkle_idx, 1] += a.twinkle_rgb[:, 1] * mod
            flat[a.twinkle_idx, 2] += a.twinkle_rgb[:, 2] * mod

    def fuse(
        self,
        path: Callable[[float], Tuple[float, float]],
        t: float,
        heat: float,
        chars: str = DEFAULT_FUSE_CHARS,
    ) -> None:
        """Render the ascending firework rocket head and glowing ASCII spark trail."""
        s = self.scale
        hx, hy = path(t)
        hx_s, hy_s = hx * s, hy * s

        # Soft warm ambient glow around rising rocket
        self._add_glow(hx_s, hy_s, 30.0 * s, (1.15 * heat, 0.72 * heat, 0.28 * heat), power=1.7)
        self._add_glow(hx_s, hy_s, 11.0 * s, (3.20 * heat, 2.55 * heat, 1.45 * heat), power=2.2)

        # Glowing character trail descending behind the head
        steps = 28
        trail_dt = 0.022
        for i in range(steps):
            ti = t - i * trail_dt
            if ti < 0.0:
                break
            px, py = path(ti)
            frac = i / float(steps)
            fade = (1.0 - frac) ** 1.45
            jitter_x = math.sin(ti * 85.0 + i * 2.1) * (1.2 + 3.2 * frac)
            jitter_y = math.cos(ti * 71.0 + i * 1.3) * 1.0
            sx = (px + jitter_x) * s
            sy = (py + jitter_y) * s

            # Heat cools from blazing white-gold to amber-orange
            if frac < 0.25:
                col = mix_rgb((2.8, 2.6, 2.1), (1.95, 1.40, 0.58), frac / 0.25)
            else:
                col = mix_rgb((1.95, 1.40, 0.58), (0.85, 0.38, 0.12), (frac - 0.25) / 0.75)

            ch_idx = min(len(chars) - 1, int(frac * len(chars) + (int(t * 24) + i) % 2) % len(chars))
            self._stamp_glyph(chars[ch_idx], sx, sy, col, gain=fade * heat * 0.92)

        # Bright crisp spark scatter around tail
        rng = np.random.default_rng(int(t * 40.0) + 17)
        n_sparks = 34
        ages = rng.uniform(0.0, 0.45, n_sparks)
        sx_list, sy_list, rr, gg, bb = [], [], [], [], []
        for a in ages:
            ti = t - float(a)
            if ti < 0.0:
                continue
            px, py = path(ti)
            drift_x = float(rng.normal(0.0, 5.5 + 14.0 * a))
            drift_y = float(a * a * 90.0 + rng.uniform(-3.0, 8.0))
            fade = (1.0 - float(a) / 0.45) ** 1.5
            sx_list.append((px + drift_x) * s)
            sy_list.append((py + drift_y) * s)
            rr.append(2.0 * fade * heat)
            gg.append(1.45 * fade * heat)
            bb.append(0.55 * fade * heat)
        if sx_list:
            self._splat_points(
                np.array(sx_list, dtype=np.float32),
                np.array(sy_list, dtype=np.float32),
                np.array(rr, dtype=np.float32),
                np.array(gg, dtype=np.float32),
                np.array(bb, dtype=np.float32),
            )

        # Blazing rocket tip core
        self._stamp_glyph("*", hx_s, hy_s, (3.4, 3.1, 2.5), gain=heat * 1.15)

    def flash(self, center: Tuple[float, float], age: float) -> None:
        """Draw the bright radial ignition flash at the moment the main shell bursts."""
        if age < 0.0 or age > 1.35:
            return
        cx, cy = center[0] * self.scale, center[1] * self.scale
        env = math.exp(-age * 4.8)
        self._add_glow(cx, cy, (215.0 + 180.0 * age) * self.scale, (0.42 * env, 0.36 * env, 0.28 * env), power=1.5)
        core_env = math.exp(-age * 8.5)
        self._add_glow(cx, cy, (96.0 + 80.0 * age) * self.scale, (1.65 * core_env, 1.50 * core_env, 1.25 * core_env), power=2.0)

    def chrysanthemum(self, center: Tuple[float, float], spread: float) -> None:
        """Render the giant opening champagne-gold chrysanthemum & cyan/violet flower core."""
        if spread < 0.0:
            return
        age = max(0.0, self.t - BREAK)
        if age > 3.65:
            return

        s = self.scale
        cx, cy = center[0] * s, center[1] * s
        g = self.assets.opening

        # Outer golden-silver chrysanthemum streams
        outer_fade = max(0.0, 1.0 - max(0.0, age - 0.95) / 2.25) ** 1.45
        if outer_fade > 0.01:
            base_r = (325.0 * (1.0 - math.exp(-spread * 1.85)) + 34.0 * spread) * s
            droop_g = 32.0 * s
            m_steps = 11
            t_offs = np.linspace(0.0, 0.28, m_steps, dtype=np.float32)[None, :]
            head_t = np.float32(age)
            sample_t = np.maximum(0.0, head_t - t_offs)
            sample_spread = sample_t * (1.0 - 0.27 * np.exp(-sample_t))
            rr_prof = (325.0 * (1.0 - np.exp(-sample_spread * 1.85)) + 34.0 * sample_spread) * s

            spd = g["speed"][:, None]
            xs = cx + g["dx"][:, None] * rr_prof * spd
            ys = cy + g["dy"][:, None] * rr_prof * spd + 0.5 * droop_g * (sample_t ** 1.85)

            trail_fade = np.linspace(1.0, 0.08, m_steps, dtype=np.float32)[None, :] ** 1.25
            # Slight beaded sparkle along each stream matching the video texture
            bead = 0.72 + 0.42 * (np.sin(sample_t * 58.0 + g["phase"][:, None]) * 0.5 + 0.5)
            intensity = outer_fade * g["bright"][:, None] * trail_fade * bead * 1.28

            # Warm white-gold core transitioning to rich champagne tips
            cm = g["color_mix"][:, None]
            c_r = 1.15 * (1.0 - cm * 0.12)
            c_g = 1.06 * (1.0 - cm * 0.20)
            c_b = 0.88 * (1.0 - cm * 0.36)
            self._splat_points(xs.ravel(), ys.ravel(), (intensity * c_r).ravel(), (intensity * c_g).ravel(), (intensity * c_b).ravel())

            # Brighter crisp tips on leading edge
            tip_t = head_t
            tip_r = base_r * g["speed"]
            tx = cx + g["dx"] * tip_r
            ty = cy + g["dy"] * tip_r + 0.5 * droop_g * (tip_t ** 1.85)
            ti = outer_fade * g["bright"] * 1.85
            self._splat_stars(tx, ty, ti * 1.20, ti * 1.12, ti * 0.94, wing=0.40)

        # Iconic inner alternating cyan-blue & violet-purple flower pistil (age ~ 0.30..2.15)
        pistil_age = age - 0.24
        if 0.0 <= pistil_age <= 2.15:
            p_env = min(1.0, pistil_age / 0.18) * max(0.0, 1.0 - max(0.0, pistil_age - 0.65) / 1.48) ** 1.55
            p_rad = 176.0 * (1.0 - math.exp(-pistil_age * 2.95)) * s
            # Subtle ambient cyan-violet wash inside the flower
            self._add_glow(cx, cy, max(16.0, p_rad * 0.88), (0.08 * p_env, 0.13 * p_env, 0.24 * p_env), power=1.6)

            m_p = 8
            offs = np.linspace(0.0, 0.22, m_p, dtype=np.float32)[None, :]
            st = np.maximum(0.0, pistil_age - offs)
            sr = 176.0 * (1.0 - np.exp(-st * 2.95)) * s
            px = cx + g["pdx"][:, None] * sr * g["pspeed"][:, None]
            py = cy + g["pdy"][:, None] * sr * g["pspeed"][:, None] + 0.5 * 14.0 * s * (st ** 1.8)
            pf = np.linspace(1.0, 0.10, m_p, dtype=np.float32)[None, :] ** 1.35 * p_env * g["pbright"][:, None] * 1.15
            pc = g["pcol"]
            self._splat_points(
                px.ravel(), py.ravel(),
                (pf * pc[:, 0:1]).ravel(),
                (pf * pc[:, 1:2]).ravel(),
                (pf * pc[:, 2:3]).ravel(),
            )
            # Crisp flower petal tips
            htx = cx + g["pdx"] * p_rad * g["pspeed"]
            hty = cy + g["pdy"] * p_rad * g["pspeed"] + 0.5 * 14.0 * s * (pistil_age ** 1.8)
            tf = p_env * g["pbright"] * 1.65
            self._splat_stars(htx, hty, tf * pc[:, 0], tf * pc[:, 1], tf * pc[:, 2], wing=0.36)

    def silver_tips(self, center: Tuple[float, float], age: float) -> None:
        """Render sparkling silver-white crackling tips and lingering golden halo."""
        if age < 0.72 or age > 4.25:
            return
        s = self.scale
        cx, cy = center[0] * s, center[1] * s
        g = self.assets.opening

        env = min(1.0, (age - 0.72) / 0.42) * max(0.0, 1.0 - max(0.0, age - 1.55) / 2.70) ** 1.55
        if env <= 0.01:
            return

        # Expand gracefully with mild gravity droop to form the wide ring shown in video
        spread = age * (1.0 - 0.27 * math.exp(-age))
        rad = (285.0 * (1.0 - math.exp(-spread * 1.45)) + 26.0 * spread) * s
        tx = cx + g["tdx"] * rad * g["tspeed"]
        ty = cy + g["tdy"] * rad * g["tspeed"] + 0.5 * 22.0 * s * g["tdrop"] * ((age - 0.5) ** 1.65)

        # High-frequency strobe twinkle creates authentic silver crackling sparkle
        strobe = np.maximum(0.0, np.sin(age * g["tfreq"] + g["tphase"])) ** 2.6
        # Keep subtle warm-gold base glitter alive between strobes
        gold_base = 0.24 + 0.20 * np.sin(age * 9.0 + g["tphase"] * 0.7)
        rv = env * (gold_base * 1.15 + strobe * 2.55)
        gv = env * (gold_base * 0.92 + strobe * 2.50)
        bv = env * (gold_base * 0.56 + strobe * 2.62)
        self._splat_stars(tx, ty, rv, gv, bv, wing=0.45)

    def burst(self, shell: Shell, dt: float) -> None:
        """Render a single aerial shell at local age `dt` using vectorized physics."""
        if dt < 0.0 or dt >= shell.life:
            return
        s = self.scale
        cx, cy = shell.x * s, shell.y * s
        g = shell.geometry()
        life = shell.life
        u = dt / life

        # Initial ignition flash proportional to shell radius
        if dt < 0.55:
            fenv = math.exp(-dt * 6.5) * shell.intensity
            c0 = shell.palette[1]
            self._add_glow(cx, cy, shell.radius * 0.85 * s, (c0[0] * 0.28 * fenv, c0[1] * 0.28 * fenv, c0[2] * 0.28 * fenv), power=1.55)
            self._add_glow(cx, cy, shell.radius * 0.30 * s, (0.95 * fenv, 0.92 * fenv, 0.86 * fenv), power=2.2)

        # Smooth shell-wide fade curve (bright expansion, graceful lingering tail)
        fade_in = min(1.0, dt / 0.08)
        if shell.kind in ("brocade", "willow"):
            fade_out = max(0.0, 1.0 - max(0.0, u - 0.34) / 0.66) ** 1.65
        else:
            fade_out = max(0.0, 1.0 - max(0.0, u - 0.26) / 0.74) ** 1.55
        env = fade_in * fade_out * shell.intensity
        if env <= 0.008:
            return

        # Vectorized filament trails (head + M-1 trailing samples)
        m = shell.trail_steps
        drag = shell.drag
        grav = shell.gravity * s
        radius = shell.radius * s
        norm_drag = 1.0 - math.exp(-drag * life * 0.58)
        rad_scale = radius / max(norm_drag, 0.25)

        t_offs = np.linspace(0.0, shell.trail_span * (0.65 + 0.55 * u), m, dtype=np.float32)[None, :]
        st = np.maximum(0.0, dt - t_offs)
        disp = rad_scale * (1.0 - np.exp(-drag * st))
        spd = g["speed"][:, None]
        xs = cx + g["dx"][:, None] * disp * spd
        ys = cy + g["dy"][:, None] * disp * spd + 0.5 * grav * g["grav_var"][:, None] * (st ** 1.88)

        # Trail brightness falloff + crisp segmented sparkle beads
        if shell.kind in ("brocade", "willow"):
            trail_env = np.linspace(1.0, 0.14, m, dtype=np.float32)[None, :] ** 1.15
        else:
            trail_env = np.linspace(1.0, 0.07, m, dtype=np.float32)[None, :] ** 1.38

        sparkle = 1.0 - shell.twinkle * 0.35 + shell.twinkle * 0.48 * (
            np.sin(st * g["freq"][:, None] * 2.4 + g["phase"][:, None]) * 0.5 + 0.5
        )
        per_ray_fade = np.clip((1.0 - (u / g["life_var"][:, None]) ** 2.2), 0.0, 1.0)
        amp = env * g["bright"][:, None] * trail_env * sparkle * per_ray_fade

        # Palette progression: hot white-tinted core -> vivid mid -> richer tip
        p_core, p_mid, p_tip = shell.palette
        mix_t = np.clip(u * 1.15 + np.linspace(0.0, 0.55, m, dtype=np.float32)[None, :] * 0.55, 0.0, 1.0)
        w0 = np.clip(1.0 - mix_t * 2.0, 0.0, 1.0)
        w2 = np.clip((mix_t - 0.5) * 2.0, 0.0, 1.0)
        w1 = 1.0 - w0 - w2

        rr = amp * (w0 * p_core[0] + w1 * p_mid[0] + w2 * p_tip[0])
        gg = amp * (w0 * p_core[1] + w1 * p_mid[1] + w2 * p_tip[1])
        bb = amp * (w0 * p_core[2] + w1 * p_mid[2] + w2 * p_tip[2])
        self._splat_points(xs.ravel(), ys.ravel(), rr.ravel(), gg.ravel(), bb.ravel())

        # Crisp '+' star heads at leading tip of each ray
        h_disp = disp[:, 0] * g["speed"]
        hx = cx + g["dx"] * h_disp
        hy = cy + g["dy"] * h_disp + 0.5 * grav * g["grav_var"] * (dt ** 1.88)
        crackle_boost = np.ones(shell.rays, dtype=np.float32)
        if u > 0.36:
            tw = np.maximum(0.0, np.sin(dt * g["freq"] * 1.35 + g["phase"])) ** 2.2
            crackle_boost = 0.72 + g["is_crackle"] * tw * 2.45
        h_amp = env * g["bright"] * per_ray_fade[:, 0] * crackle_boost * 1.35
        # Blend tips slightly hotter/whiter during crackle bursts
        wh = np.clip((crackle_boost - 1.0) * 0.45, 0.0, 0.85)
        hr = h_amp * (p_mid[0] * (1.0 - wh) + 1.35 * wh)
        hg = h_amp * (p_mid[1] * (1.0 - wh) + 1.32 * wh)
        hb = h_amp * (p_mid[2] * (1.0 - wh) + 1.28 * wh)
        self._splat_stars(hx, hy, hr, hg, hb, wing=0.38)

        # Optional secondary inner pistil core
        if shell.core_palette is not None and g["cdx"].size > 0 and u < 0.78:
            c_env = fade_in * max(0.0, 1.0 - max(0.0, u - 0.18) / 0.60) ** 1.55 * shell.intensity
            c_disp = rad_scale * (1.0 - np.exp(-drag * 1.15 * dt)) * g["cspeed"]
            ccx = cx + g["cdx"] * c_disp
            ccy = cy + g["cdy"] * c_disp + 0.5 * grav * 0.65 * (dt ** 1.85)
            pc0, pc1, _ = shell.core_palette
            ctw = 0.78 + 0.28 * np.sin(dt * 16.0 + g["cphase"])
            ca = c_env * g["cbright"] * ctw * 1.25
            cmix = min(1.0, u * 1.45)
            self._splat_stars(
                ccx, ccy,
                ca * (pc0[0] * (1.0 - cmix) + pc1[0] * cmix),
                ca * (pc0[1] * (1.0 - cmix) + pc1[1] * cmix),
                ca * (pc0[2] * (1.0 - cmix) + pc1[2] * cmix),
                wing=0.34,
            )

    def bloom(self, shell: Shell, dt: float) -> None:
        """Alias for `burst`, matching the prompt snippet."""
        self.burst(shell, dt)

    def reflect(self, t: float) -> None:
        """Render the animated perspective-rippled river reflection below the bridge."""
        a = self.assets
        sky_img = self.hdr[:self.water_y]

        # Multi-frequency horizontal wave displacement scaled with river depth
        d = a.water_depth
        y_px = np.arange(a.water_h, dtype=np.float32)[:, None]
        wave = (
            np.sin(y_px * 0.42 - t * 4.8) * (1.4 + 6.5 * d)
            + np.sin(y_px * 0.19 + t * 2.9 + a.water_wx * 0.018) * (0.9 + 4.2 * d)
            + np.cos(y_px * 0.73 - t * 6.4 - a.water_wx * 0.009) * (0.6 + 2.5 * d)
        )
        map_x = (a.water_wx + wave).astype(np.float32)
        map_y = a.water_src_y

        reflected = cv2.remap(
            sky_img, map_x, map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        # Horizontal liquid-light smear gives authentic shimmering river streaks
        k_w = max(5, int(round(19 * self.scale)) | 1)
        streaked = cv2.GaussianBlur(reflected, (k_w, 3), sigmaX=k_w * 0.42, sigmaY=0.9)
        combined = reflected * 0.34 + streaked * 0.92

        # Crisp animated ripple glint modulation + vibrant reflection gain
        glint = 0.84 + 0.32 * np.sin(y_px * 0.92 - t * 5.8 + np.sin(a.water_wx * 0.032 + t * 1.4) * 2.2)
        self.hdr[self.water_y:, :, :] = combined * a.water_tint * glint[:, :, None]

        # Thin dark rippling seam right where bridge piers meet the water
        seam_h = max(2, int(round(3 * self.scale)))
        self.hdr[self.water_y:self.water_y + seam_h, :, :] *= 0.42

    def expose(self) -> np.ndarray:
        """Apply multi-scale HDR bloom, filmic tone mapping, text overlay, and return RGB uint8."""
        a = self.assets
        hdr = self.hdr

        # Multi-scale optical bloom on downsampled HDR buffers for speed & creamy glow
        half = cv2.resize(hdr, (a.w2, a.h2), interpolation=cv2.INTER_AREA)
        blur_tight = cv2.GaussianBlur(half, (0, 0), sigmaX=max(1.8, 3.6 * self.scale))
        quarter = cv2.resize(half, (a.w4, a.h4), interpolation=cv2.INTER_AREA)
        blur_wide = cv2.GaussianBlur(quarter, (0, 0), sigmaX=max(3.2, 6.2 * self.scale))

        bloom_tight = cv2.resize(blur_tight, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        bloom_wide = cv2.resize(blur_wide, (self.w, self.h), interpolation=cv2.INTER_LINEAR)

        # In-place bloom combine + fast sqrt-indexed C++ SIMD ACES/gamma LUT
        np.add(hdr, bloom_tight * np.float32(0.54), out=hdr)
        np.add(hdr, bloom_wide * np.float32(0.34), out=hdr)
        np.clip(hdr, 0.0, 5.0, out=hdr)
        cv2.sqrt(hdr, dst=hdr)
        q_idx = cv2.convertScaleAbs(hdr, alpha=a.hdr_lut_scale)
        out = cv2.LUT(q_idx, a.tone_lut)

        self._composite_animated_text(out)
        return out

    def _draw_diamond_glint(
        self,
        buf: np.ndarray,
        gx: float,
        gy: float,
        radius: float,
        strength: float,
    ) -> None:
        """Additive-blend a crisp 4-point diamond star glint onto the float32 ROI."""
        if strength <= 0.04 or radius < 1.5:
            return
        h, w = buf.shape[:2]
        rad = int(math.ceil(radius)) + 1
        x0, x1 = max(0, int(round(gx)) - rad), min(w, int(round(gx)) + rad + 1)
        y0, y1 = max(0, int(round(gy)) - rad), min(h, int(round(gy)) + rad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = np.abs(xx - gx)
        dy = np.abs(yy - gy)
        # Tapered horizontal & vertical star rays + bright pinpoint core
        arm_h = np.exp(-dy * 1.65) * np.clip(1.0 - dx / radius, 0.0, 1.0) ** 1.7
        arm_v = np.exp(-dx * 1.65) * np.clip(1.0 - dy / radius, 0.0, 1.0) ** 1.7
        core = np.exp(-(dx * dx + dy * dy) / max(radius * 0.16, 0.9))
        flare = np.clip((arm_h * 0.85 + arm_v * 0.85 + core * 1.15) * strength, 0.0, 1.8)
        buf[y0:y1, x0:x1, 0] += flare * 1.02
        buf[y0:y1, x0:x1, 1] += flare * 0.96
        buf[y0:y1, x0:x1, 2] += flare * 0.80

    def _composite_animated_text(self, out: np.ndarray) -> None:
        """Composite animated countdown or glamorous metallic greeting with shimmer & glints."""
        a = self.assets
        if self.t < BREAK:
            beat_len = BREAK / 3.0
            beat_idx = min(2, int(self.t / beat_len))
            key = ("3", "2", "1")[beat_idx]
            u = max(0.0, min(1.0, (self.t - beat_idx * beat_len) / beat_len))
            anim_scale = 1.0 + 0.34 * math.exp(-u * 8.5)
            fade_in = min(1.0, u / 0.08)
            fade_out = 1.0 - max(0.0, (u - 0.80) / 0.20) ** 1.6
            alpha_env = fade_in * fade_out
            dy = -math.sin(u * math.pi * 0.5) * 3.0 * self.scale
            glow_gain = 0.68 + 0.92 * math.exp(-u * 6.0)
            flare = math.exp(-u * 7.0) * 0.65
            is_title = False
            age = u
        else:
            age = self.t - BREAK
            key = "title"
            # Elastic pop-out synced with the opening chrysanthemum shockwave
            reveal_scale = 0.68 + 0.32 * (1.0 - math.exp(-age * 7.5)) + 0.065 * math.exp(-age * 5.0) * math.sin(age * 11.0)
            breath = 1.0 + 0.015 * math.sin(age * 2.2)
            anim_scale = reveal_scale * breath
            fade_in = min(1.0, age / 0.24)
            fade_out = max(0.0, min(1.0, (LOOP_DURATION - self.t) / 0.65))
            alpha_env = fade_in * fade_out
            dy = math.sin(age * 1.65) * 2.8 * self.scale
            flare = math.exp(-age * 3.8)
            glow_gain = 0.78 + 0.28 * math.sin(age * 3.1) + flare * 1.25
            is_title = True

        if alpha_env <= 0.005:
            return

        ov = a.text_overlays[key]
        layers = ov["layers"]
        rw, rh = int(ov["rw"]), int(ov["rh"])
        base_rgb = ov["base_rgb"]

        # Position the ROI centered on (a.cx, a.cy + dy) and clip strictly to frame bounds
        cx_dst = float(a.cx)
        cy_dst = float(a.cy) + dy
        x0 = max(0, int(math.floor(cx_dst - rw * 0.5)))
        y0 = max(0, int(math.floor(cy_dst - rh * 0.5)))
        x1 = min(self.w, x0 + rw)
        y1 = min(self.h, y0 + rh)
        if x1 <= x0 or y1 <= y0:
            return

        # Single fast affine warp over all 4 packed channels (alpha, shadow, glow_tight, glow_wide)
        mat = cv2.getRotationMatrix2D((rw * 0.5, rh * 0.5), 0.0, anim_scale)
        warped = cv2.warpAffine(
            layers, mat, (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )
        # Keep ROI slice aligned with the screen crop
        vw, vh = x1 - x0, y1 - y0
        sl = warped[:vh, :vw]
        g_alpha = sl[:, :, 0:1] * alpha_env
        shadow_k = (0.78 + 0.16 * flare) if is_title else 0.56
        g_shadow = sl[:, :, 1:2] * (alpha_env * shadow_k)
        g_tight = sl[:, :, 2:3] * (alpha_env * glow_gain)
        g_wide = sl[:, :, 3:4] * (alpha_env * glow_gain)

        roi = out[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)

        # Dark halo behind letters for sharp legibility over bright explosions
        roi *= (1.0 - g_shadow)

        # Glamorous outer champagne-gold aura + inner pearl-white glow
        outer_tint = np.array([1.00, 0.80, 0.44], dtype=np.float32)
        inner_tint = np.array([1.00, 0.94, 0.80], dtype=np.float32)
        roi += g_wide * outer_tint * (0.52 if is_title else 0.40)
        roi += g_tight * inner_tint * (0.48 if is_title else 0.42)

        # Metallic vertical gradient inside the letterforms + entrance flash flare
        fill_rgb = base_rgb[:vh, :vw].copy()
        if flare > 0.01:
            fill_rgb += flare * np.array([0.85, 0.80, 0.68], dtype=np.float32)

        # Silky diagonal metallic light-sweep shimmer ("parıltı geçişi") every 2.2s
        if is_title:
            ux = ov["ux"][:, :vw]
            uy = ov["uy"][:vh, :]
            s_pos = ((age % 2.2) / 2.2) * 1.85 - 0.42
            band = np.exp(-(((ux - uy * 0.28 - s_pos) / 0.085) ** 2))
            fill_rgb += (band * 1.05)[:, :, None] * np.array([1.00, 0.99, 0.94], dtype=np.float32)

        roi = roi * (1.0 - g_alpha) + np.clip(fill_rgb, 0.0, 2.0) * g_alpha

        # Dancing 4-point diamond star glints anchored to actual glyph strokes
        if is_title and alpha_env > 0.15:
            glint_pts = ov["glint_pts"]
            cx_l, cy_l = rw * 0.5, rh * 0.5
            max_rad = max(6.5, 12.5 * self.scale)
            for gx, gy, phase, freq in glint_pts:
                tw = max(0.0, math.sin(age * freq + phase))
                if tw < 0.42:
                    continue
                peak = ((tw - 0.42) / 0.58) ** 2.0
                sx = cx_l + (gx - cx_l) * anim_scale
                sy = cy_l + (gy - cy_l) * anim_scale
                self._draw_diamond_glint(roi, sx, sy, max_rad * (0.55 + 0.60 * peak), peak * alpha_env * 1.35)

        out[y0:y1, x0:x1] = np.clip(roi * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


# Alias matching user prompt snippet
NightSky = RiverSky


# ---------------------------------------------------------------------------
# Top-level frame function (matching `2027.py` in the video)
# ---------------------------------------------------------------------------

def fireworks(t: float) -> np.ndarray:
    """Render one RGB uint8 frame of the fireworks show at timestamp `t` seconds."""
    t_mod = float(t) % LOOP_DURATION
    sky = RiverSky(t_mod)
    if t_mod < BREAK:
        path = ascent(CENTER, BREAK)
        heat = flame(t_mod / BREAK)
        sky.fuse(path, t_mod, heat, DEFAULT_FUSE_CHARS)
    else:
        age = t_mod - BREAK
        sky.flash(CENTER, age)
        spread = age * (1.0 - 0.27 * math.exp(-age))
        sky.chrysanthemum(CENTER, spread)
        sky.silver_tips(CENTER, age)
        for shell in bouquet:
            dt = t_mod - shell.time
            if 0.0 <= dt < shell.life:
                sky.burst(shell, dt)
    sky.reflect(t_mod)
    return sky.expose()


# ---------------------------------------------------------------------------
# CLI: Live player, MP4 exporter, and diagnostic keyframe previewer
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Lightweight Windows MCI audio player (zero extra dependencies)
# ---------------------------------------------------------------------------

class AudioPlayer:
    """Plays MP3/WAV audio via built-in Windows winmm MCI; no-ops gracefully elsewhere."""

    def __init__(self) -> None:
        self.alias = f"fw2027_{os.getpid()}"
        self.ready = False
        self.muted = False
        self.last_error = 0
        self._winmm = ctypes.windll.winmm if sys.platform == "win32" else None

    def _mci(self, command: str) -> int:
        if self._winmm is None:
            return -1
        buf = ctypes.create_unicode_buffer(256)
        err = int(self._winmm.mciSendStringW(command, buf, 255, 0))
        self.last_error = err
        return err

    def open(self, path: str) -> bool:
        """Open an audio file using mpegvideo MCI device and switch to milliseconds."""
        if self._winmm is None or not path or not os.path.isfile(path):
            return False
        abs_path = os.path.abspath(path)
        self.close()
        err = self._mci(f'open "{abs_path}" type mpegvideo alias {self.alias}')
        if err != 0:
            return False
        if self._mci(f"set {self.alias} time format milliseconds") != 0:
            self.close()
            return False
        self.ready = True
        return True

    def _apply_volume(self) -> int:
        if not self.ready:
            return -1
        vol = 0 if self.muted else 1000
        return self._mci(f"setaudio {self.alias} volume to {vol}")

    def play_from(self, start_sec: float) -> None:
        """Restart playback from `start_sec` seconds."""
        if not self.ready:
            return
        start_ms = max(0, int(round(float(start_sec) * 1000.0)))
        self._mci(f"stop {self.alias}")
        self._mci(f"play {self.alias} from {start_ms}")
        self._apply_volume()

    def seek_stopped(self, start_sec: float) -> int:
        """Stop playback and seek silently to `start_sec` seconds."""
        if not self.ready:
            return -1
        start_ms = max(0, int(round(float(start_sec) * 1000.0)))
        self._mci(f"stop {self.alias}")
        return self._mci(f"seek {self.alias} to {start_ms}")

    def pause(self) -> None:
        if self.ready:
            self._mci(f"pause {self.alias}")

    def resume(self) -> None:
        if self.ready:
            self._mci(f"resume {self.alias}")
            self._apply_volume()

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        self._apply_volume()
        return self.muted

    def close(self) -> None:
        if self._winmm is not None:
            self._mci(f"stop {self.alias}")
            self._mci(f"close {self.alias}")
        self.ready = False


def run_live(
    scale: float,
    target_fps: int = 30,
    music_path: Optional[str] = None,
    music_start: float = MUSIC_START,
    use_music: bool = True,
) -> None:
    """Open an interactive real-time preview window for the looping show."""
    global _ACTIVE_SCALE
    _ACTIVE_SCALE = scale
    # Warm up cache before timing starts
    get_assets(scale)

    audio = AudioPlayer()
    if use_music:
        candidate = music_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), DEFAULT_MUSIC_FILE)
        if os.path.isfile(candidate):
            if audio.open(candidate):
                mins, secs = divmod(int(round(music_start)), 60)
                print(f"Audio loaded: {os.path.basename(candidate)} (starting at {mins}:{secs:02d})")
            else:
                print(f"Warning: could not open audio '{candidate}' (MCI error {audio.last_error})")
        elif music_path is not None:
            print(f"Warning: audio file not found: {candidate}")

    win_name = "Happy New Year 2027 - 2027.py"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    paused = False
    elapsed = 0.0
    last_tick = time.perf_counter()
    frame_interval = 1.0 / max(1, target_fps)
    shot_count = 0

    audio.play_from(music_start)
    print("Controls: [Space] Pause/Resume  |  [R] Restart  |  [M] Mute  |  [S] Screenshot  |  [Q/Esc] Quit")
    try:
        while True:
            now = time.perf_counter()
            if not paused:
                next_elapsed = elapsed + (now - last_tick)
                if next_elapsed >= LOOP_DURATION:
                    elapsed = next_elapsed % LOOP_DURATION
                    audio.play_from(music_start)
                else:
                    elapsed = next_elapsed
            last_tick = now

            frame_start = time.perf_counter()
            rgb_frame = fireworks(elapsed)
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            cv2.imshow(win_name, bgr_frame)

            render_ms = (time.perf_counter() - frame_start) * 1000.0
            wait_ms = max(1, int(round(frame_interval * 1000.0 - render_ms)))
            key = cv2.waitKey(wait_ms) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
                if paused:
                    audio.pause()
                else:
                    audio.resume()
            elif key in (ord("r"), ord("R")):
                elapsed = 0.0
                last_tick = time.perf_counter()
                if paused:
                    audio.seek_stopped(music_start)
                else:
                    audio.play_from(music_start)
            elif key in (ord("m"), ord("M")):
                muted = audio.toggle_mute()
                print("Audio: Muted" if muted else "Audio: Unmuted")
            elif key in (ord("s"), ord("S")):
                shot_count += 1
                out_name = f"2027_shot_{shot_count:02d}_{elapsed:.2f}s.png"
                cv2.imwrite(out_name, bgr_frame)
                print(f"Saved screenshot: {out_name}")

            # Exit cleanly if the user closed the window via the X button
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        audio.close()
        cv2.destroyAllWindows()


def export_video(out_path: str, scale: float, fps: int = 30) -> None:
    """Render the full show loop to an MP4 video file."""
    global _ACTIVE_SCALE
    _ACTIVE_SCALE = scale
    assets = get_assets(scale)

    total_frames = int(round(LOOP_DURATION * fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, float(fps), (assets.w, assets.h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {out_path}")

    print(f"Exporting {total_frames} frames ({assets.w}x{assets.h} @ {fps} fps) -> {out_path}")
    t0 = time.perf_counter()
    try:
        for i in range(total_frames):
            ts = i / float(fps)
            rgb_frame = fireworks(ts)
            writer.write(cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
            if (i + 1) % 30 == 0 or i + 1 == total_frames:
                pct = (i + 1) * 100.0 / total_frames
                print(f"  {i + 1:4d}/{total_frames} ({pct:5.1f}%)")
    finally:
        writer.release()
    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s ({total_frames / max(elapsed, 1e-6):.1f} render fps)")


def render_preview_frames(out_dir: str, scale: float) -> None:
    """Render representative PNG keyframes and report render performance."""
    global _ACTIVE_SCALE
    _ACTIVE_SCALE = scale
    os.makedirs(out_dir, exist_ok=True)
    # Warm up static scene assets outside per-frame benchmark
    assets = get_assets(scale)

    timestamps = [1.5, 3.0, 3.6, 4.3, 5.2, 6.2, 8.2, 10.2, 12.2, 15.8]
    times_ms: List[float] = []
    print(f"Rendering {len(timestamps)} preview frames at {assets.w}x{assets.h} (scale={scale}) -> {out_dir}")
    for ts in timestamps:
        t0 = time.perf_counter()
        rgb_frame = fireworks(ts)
        ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(ms)
        path = os.path.join(out_dir, f"frame_{ts:05.2f}s.png")
        cv2.imwrite(path, cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR))
        print(f"  t={ts:5.2f}s -> {path} ({ms:5.1f} ms)")

    avg_ms = sum(times_ms) / len(times_ms)
    print(f"Average frame time: {avg_ms:.1f} ms ({1000.0 / max(avg_ms, 1e-6):.1f} FPS)")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Happy New Year 2027 fireworks show.")
    parser.add_argument("--hd", action="store_true", help="Render at native 1080x980 resolution.")
    parser.add_argument("--scale", type=float, default=None, help="Custom render scale (default: 0.70).")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS for playback or --export.")
    parser.add_argument("--music", type=str, default=None, help="Path to MP3/WAV track (default: music.mp3).")
    parser.add_argument("--music-start", type=float, default=MUSIC_START, help="Audio start time in seconds (default: 74.0).")
    parser.add_argument("--no-music", action="store_true", help="Disable audio playback.")
    parser.add_argument("--export", type=str, default=None, help="Export full loop to an MP4 file (video only).")
    parser.add_argument("--preview-frames", type=str, default=None, help="Save keyframe PNGs and benchmark.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.scale is not None:
        scale = max(0.35, min(1.5, float(args.scale)))
    elif args.hd:
        scale = 1.0
    else:
        scale = DEFAULT_SCALE

    if args.preview_frames:
        render_preview_frames(args.preview_frames, scale)
    elif args.export:
        export_video(args.export, scale, fps=max(10, args.fps))
    else:
        run_live(
            scale,
            target_fps=max(10, args.fps),
            music_path=args.music,
            music_start=max(0.0, float(args.music_start)),
            use_music=not args.no_music,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
