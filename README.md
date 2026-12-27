# Monochrome Galaxy Loop — Cloud Showcase

An 18-second, mathematically seamless monochrome galaxy animation, rendered on **GitHub Actions** from a single source image.

| Asset | Spec |
|---|---|
| `monochrome_galaxy_4k60_hevc10.mp4` | 2160×3840 @ 60 fps, 18 s (1080 frames), HEVC Main 10 (`yuv420p10le`, `hvc1`) + AAC 320 kbps |
| `monochrome_galaxy_1080p60_h264.mp4` | 1080×1920 @ 60 fps, 18 s, H.264 High 8-bit (`yuv420p`) + AAC 320 kbps |
| `monochrome_galaxy_soundtrack_18s.wav` | 18.0 s seamless ambient loop, 48 kHz stereo 24-bit |
| `poster.png` / `contact_sheet.png` | 4K poster frame and 4×1 contact sheet |

## Pipeline

1. **`src/prep_layers.py`** — crops the source image to 9:16, upscales to 1080×1920, separates compact stars from nebula, splits smooth gas from sharp filaments, builds foreground-cloud / core / bloom / spiral-wave masks, and generates a 64×64 void-and-cluster blue-noise dither tile.
2. **`src/render_galaxy.cpp`** — C++20 multi-threaded VFX renderer:
   - arbitrary output resolution (`--width/--height`), fps, frame range (`--start/--end` of `--total-frames`)
   - 100% periodic loop functions (`θ = 2π · frame / total_frames`)
   - divergence-free curl-noise advection, differential elliptical swirl, outward spiral light wave, 3D parallax foreground clouds, asynchronous star twinkle, floating dust motes
   - blue-noise threshold dithering at 8-bit or 10-bit precision, piped as `gray` / `gray16le` into ffmpeg
   - deterministic portable build (no CPU-specific floating-point flags) so shards rendered on different runners join seamlessly
3. **`src/synth_audio.py`** — NumPy synthesizer for the seamless soundtrack. Every partial is an integer multiple of 1/18 Hz, bell tails wrap modulo N, and reverb is a circular FFT convolution, so the audio loops with no click and breathes in sync with the galaxy core.
4. **`.github/workflows/render.yml`** — GitHub Actions cloud render:
   - `plan` builds the shard matrix from `scripts/plan_matrix.py`
   - `prep` regenerates float32 layers + blue noise
   - `audio` synthesizes and verifies the soundtrack
   - `shards` matrix renders 6 × 180-frame 4K60 HEVC shards and 3 × 360-frame 1080p60 H.264 shards **in parallel**
   - `finalize` concatenates shards (stream copy), muxes AAC audio, extracts poster/contact sheet, writes `SHA256SUMS.txt`, uploads artifacts and publishes a GitHub Release (final mode)

## Run in the cloud

```bash
# Fast preview (90 frames, 1080p60 H.264, ~1.5 s clip)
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
  --cx 519.624 --cy 948.4 --total-frames 1080 --fps 60 \
  --width 1080 --height 1920 --bit-depth 8 --codec h264 --crf 15 --preset slow
```

## Layout

```
assets/galaxy_source.jpg     source image
src/                         prep, renderer, audio synth
scripts/                     CI plan + assembly
.github/workflows/render.yml cloud render workflow
work/ preview/ output/       generated locally (git-ignored)
```
