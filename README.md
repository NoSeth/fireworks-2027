# Happy New Year 2027 — Generative River Fireworks

A self-contained Python generative-art fireworks show inspired by `leo.code.art`'s `2027.py`, rendered in real time with `NumPy`, `OpenCV`, and `Pillow` — plus built-in Windows audio playback (`music.mp3` starting at `1:14`) with zero extra audio packages.

## Highlights

- **Countdown & ASCII fuse (`t < 3.30s`):** Rocket launches from behind the center arch with a glowing `"|!:.+'"` glyph spark trail and centered `3 → 2 → 1` countdown.
- **Opening chrysanthemum:** Giant champagne-gold/silver burst centered on `"Mutlu Yıllar 2027"`, featuring an animated metallic gradient, diagonal shimmer sweep, dancing 4-point star glints, inner cyan-blue & violet-purple flower pistil, and crackling silver strobe tips (`silver_tips`).
- **Synced soundtrack (`music.mp3`):** Plays automatically starting at `1:14` (`74.0s`) via built-in Windows `winmm` MCI (gracefully skipped on non-Windows systems or with `--no-music`).
- **6-act choreographed bouquet (`17.80s` loop):** Crimson & rose, teal & turquoise, royal cobalt & violet, ruby & amber, and an overlapping golden brocade grand finale.
- **Procedural city & bridge:** Starfield night sky, silhouetted skyscraper skyline with twinkling warm windows and a red spire beacon, and an illuminated multi-arch bridge.
- **Animated river reflections:** Perspective-scaled, multi-frequency horizontal ripple distortion mirroring the full sky and colorful bursts across the water.
- **Optical HDR pipeline:** Vectorized particle splatting (`np.add.at`), multi-scale downsampled Gaussian bloom, and ACES-inspired filmic tone mapping via a fast `sqrt`-indexed `cv2.LUT`.

## Requirements & Setup

Requires Python 3.9+ and the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Installed libraries: `numpy`, `opencv-python`, `Pillow`.

## Usage

```bash
# Live real-time window (default 756x686 for smooth desktop playback)
python 2027.py

# Native HD window (1080x980)
python 2027.py --hd

# Custom render scale
python 2027.py --scale 0.85

# Run without audio
python 2027.py --no-music

# Start music at a custom timestamp (in seconds)
python 2027.py --music-start 74

# Export the full 17.8s loop as an MP4 video (video only)
python 2027.py --export 2027_show.mp4 --fps 30
```

## Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `Space` | Pause / Resume (video & audio) |
| `R` | Restart from `t = 0` (`1:14` audio) |
| `M` | Mute / Unmute audio |
| `S` | Save PNG screenshot |
| `Q` / `Esc` | Quit |

## Project Files

- `2027.py` — Complete standalone renderer, choreography, live player, audio sync, and MP4 exporter.
- `music.mp3` — Background soundtrack played from `1:14`.
- `requirements.txt` — Python package dependencies.
