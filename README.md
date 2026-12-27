# Monochrome Galaxy Loop — Cloud Showcase

[![Galaxy Cloud Render](https://github.com/LeTuan0-0/monochrome-galaxy-loop/actions/workflows/render.yml/badge.svg)](https://github.com/LeTuan0-0/monochrome-galaxy-loop/actions/workflows/render.yml)

An 18-second, mathematically seamless monochrome galaxy loop, rendered entirely on **GitHub Actions** from a single source image.

- **Showcase (GitHub Pages):** https://letuan0-0.github.io/monochrome-galaxy-loop/
- **Release `showcase-v3`:** https://github.com/LeTuan0-0/monochrome-galaxy-loop/releases/tag/showcase-v3
- **Final cloud run:** https://github.com/LeTuan0-0/monochrome-galaxy-loop/actions/runs/52076511746 (4m 25s wall-clock, 9 shard runners)

## Deliverables (Release `showcase-v3`)

| Asset | Specification | Size |
|---|---|---|
| `monochrome_galaxy_4k60_hevc10.mp4` | 2160×3840 @ 60 fps, 1080 frames / 18.000 s, HEVC Main 10 (`yuv420p10le`, `hvc1`), 12.4 Mbps video, AAC-LC 48 kHz stereo 292 kbps | 28.6 MB |
| `monochrome_galaxy_1080p60_h264.mp4` | 1080×1920 @ 60 fps, 1080 frames / 18.000 s, H.264 High 8-bit (`yuv420p`), 7.5 Mbps video, AAC-LC 48 kHz stereo 292 kbps | 17.5 MB |
| `monochrome_galaxy_soundtrack_18s.wav` | 18.000 s seamless ambient loop, 48 kHz stereo 24-bit PCM, −16.0 LUFS integrated, peak −7.5 dBFS | 5.2 MB |
| `poster.png` | 2160×3840 4K still (frame at 9.0 s) | 9.3 MB |
| `contact_sheet.png` | 2184×960 contact sheet at 0 / 4.5 / 9 / 13.5 s | 1.3 MB |
| `layers_overlay.png` | 1080×1920 monochrome-toned layer decomposition overlay | 1.3 MB |
| `SHA256SUMS.txt` | SHA-256 checksums of all assets | 550 B |

## Pipeline

1. **`src/prep_layers.py`** — crops the source image to 9:16, upscales to 1080×1920, separates 2 658 compact stars from the nebula, splits smooth gas from sharp filaments, builds foreground-cloud / core / bloom / spiral-wave masks, and generates a 64×64 void-and-cluster blue-noise dither tile (`work/blue_noise.f32`).
2. **`src/render_galaxy.cpp`** — C++20 multi-threaded VFX renderer:
   - arbitrary output resolution (`--width/--height`), fps, and global frame range (`--start/--end` of `--total-frames`)
   - 100% periodic loop functions (`θ = 2π · frame / total_frames`); base layers are pre-upsampled once to target resolution (`S = W / 1080`)
   - divergence-free curl-noise advection, differential elliptical swirl, outward spiral light wave, 3D parallax foreground clouds, asynchronous star twinkle, floating dust motes
   - blue-noise threshold dithering at 8-bit or 10-bit precision, piped as `gray` / `gray16le` straight into ffmpeg (`libx264` / `libx265`, `hvc1`)
   - deterministic portable build (`-O3 -pthread`, no CPU-specific float flags) so shards rendered on different runners join seamlessly
3. **`src/synth_audio.py`** — NumPy synthesizer for the seamless soundtrack. Every partial is an integer multiple of 1/18 Hz, bell tails wrap modulo N, and reverb is a circular FFT convolution, so the audio loops with no click and breathes in sync with the galaxy core.
4. **`.github/workflows/render.yml`** — GitHub Actions cloud render:
   - `plan` builds the shard matrix from `scripts/plan_matrix.py`
   - `prep` regenerates float32 layers + blue noise (14 s)
   - `audio` synthesizes and verifies the soundtrack (27 s)
   - `shards` matrix renders **6 × 180-frame 4K60 HEVC 10-bit** shards and **3 × 360-frame 1080p60 H.264** shards in parallel (slowest shard 3m 02s)
   - `finalize` stream-copy concatenates shards, muxes AAC audio, extracts poster + contact sheet, writes `SHA256SUMS.txt`, uploads the artifact bundle and publishes the GitHub Release (46 s)
5. **`showcase/index.html`** — single-file interactive showcase (responsive, no frameworks or external dependencies): quality switcher between 1080p60 H.264 and 4K60 HEVC 10-bit, sound toggle, audio-waveform visualiser, pipeline timing, gallery, download cards. `scripts/build_site.py` turns it into the GitHub Pages build (`docs/`) and a self-contained chat-embeddable page.

## Quality checks

- **Container / streams:** ffprobe confirms 1080/1080 frames, 18.000 s, 60/1 fps, `yuv420p10le` HEVC Main 10 for the master and `yuv420p` H.264 High for the universal file; AAC-LC 48 kHz stereo starts at 0.000 s and lasts 18.000 s.
- **Loop seam (video):** full decode + frame-difference analysis over all 1080 frames — wrap-around 1079→0 difference (0.25 8-bit levels at 270×480 for the 4K master, 0.49 for 1080p) matches the encoder's keyframe boundary behaviour, and the frames before/after the seam are visually identical.
- **Loop seam (audio):** every component is periodic over exactly 18 s; no sample discontinuity at the wrap.
- **Loudness:** both muxed tracks measure −16.0 LUFS integrated, LRA 3.9 LU, peak −7.5 dBFS.
- **Determinism:** shards are encoded independently on separate runners and joined with `-c copy`; the 4K master decodes cleanly to 1080 frames.

## Run in the cloud

```bash
# Fast preview (90 frames, 1080p60 H.264, 1.5 s clip)
gh workflow run render.yml -f mode=preview

# Full showcase (4K60 HEVC10 master + 1080p60 H.264 universal + soundtrack + release)
gh workflow run render.yml -f mode=final

gh run watch
```

## Run locally

```bash
python3 src/prep_layers.py --skip-previews
python3 src/synth_audio.py --out audio/soundtrack.wav
g++ -std=c++20 -O3 -pthread -o render_galaxy src/render_galaxy.cpp

./render_galaxy --work work --out out.mp4 \
  --cx 519.6240844726562 --cy 948.3997802734375 --total-frames 1080 --fps 60 \
  --width 1080 --height 1920 --bit-depth 8 --codec h264 --crf 15 --preset slow

# Rebuild docs/ + chat page from showcase/index.html
python3 scripts/build_site.py --mode pages --out docs/index.html --copy-assets
python3 scripts/build_site.py --mode chat  --out showcase/chat_app.html
```

## Layout

```
assets/galaxy_source.jpg     source image
src/                         prep, C++ renderer, audio synth
scripts/                     CI plan, assembly, site builder
.github/workflows/render.yml cloud render workflow
showcase/index.html          showcase page source (heavy assets fetched from Release)
showcase/*.mp4|wav|png       local showcase bundle (git-ignored, built from Release assets)
docs/                        GitHub Pages build (index.html + light preview images)
work/ preview/ output/       generated locally (git-ignored)
```
