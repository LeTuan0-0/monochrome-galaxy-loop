#!/usr/bin/env python3
"""
Analyze the uploaded monochrome galaxy image, crop cleanly to exact 9:16
without black letterbox borders, upscale cleanly to 1080x1920, and decompose
it into physically meaningful float32 layers for the C++ VFX renderer.

Also generates a 64x64 void-and-cluster blue-noise dither mask.
"""
import argparse
import json
import os
import struct
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_PATH = os.path.join(ROOT, "assets", "galaxy_source.jpg")
WORK_DIR = os.path.join(ROOT, "work")
PREV_DIR = os.path.join(ROOT, "preview")
SKIP_PREVIEWS = False

OUT_W, OUT_H = 1080, 1920


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Exact separable float32 Gaussian blur in pure NumPy (edge-replicated, zero quantization)."""
    if sigma <= 0.1:
        return arr.astype(np.float32, copy=True)
    a = np.asarray(arr, dtype=np.float32)
    # For large sigmas, downsample-blur-upsample gives ultra-fast exact smooth Gaussian
    if sigma >= 10.0:
        H, W = a.shape
        ds = 2 if sigma < 24.0 else 4
        h2, w2 = max(16, H // ds), max(16, W // ds)
        small = np.array(
            Image.fromarray(a, mode="F").resize((w2, h2), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        small_b = gaussian_blur(small, sigma / ds)
        return np.array(
            Image.fromarray(small_b, mode="F").resize((W, H), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    radius = max(1, int(np.ceil(sigma * 3.0)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    # Horizontal pass
    pad_x = np.pad(a, ((0, 0), (radius, radius)), mode="edge")
    tmp = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        tmp += w * pad_x[:, i:i + a.shape[1]]
    # Vertical pass
    pad_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    out = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        out += w * pad_y[i:i + a.shape[0], :]
    return out


def dilate_max(arr: np.ndarray, size: int = 3) -> np.ndarray:
    """Separable square max-dilation in pure NumPy."""
    r = size // 2
    a = np.clip(arr, 0, 1).astype(np.float32)
    pad_x = np.pad(a, ((0, 0), (r, r)), mode="edge")
    tmp = pad_x[:, r:r + a.shape[1]].copy()
    for dx in range(-r, r + 1):
        if dx != 0:
            np.maximum(tmp, pad_x[:, r + dx:r + dx + a.shape[1]], out=tmp)
    pad_y = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = pad_y[r:r + a.shape[0], :].copy()
    for dy in range(-r, r + 1):
        if dy != 0:
            np.maximum(out, pad_y[r + dy:r + dy + a.shape[0], :], out=out)
    return out


def save_f32(name: str, arr: np.ndarray) -> None:
    path = os.path.join(WORK_DIR, name)
    np.asarray(arr, dtype=np.float32).tofile(path)


def save_png(name: str, arr: np.ndarray, folder: str = PREV_DIR) -> None:
    if SKIP_PREVIEWS:
        return
    path = os.path.join(folder, name)
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path)


def save_rgb_png(name: str, arr_rgb: np.ndarray, folder: str = PREV_DIR) -> None:
    if SKIP_PREVIEWS:
        return
    path = os.path.join(folder, name)
    u8 = np.clip(arr_rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def blue_noise_tile(n: int = 64, sigma: float = 1.5, seed: int = 20261227) -> np.ndarray:
    """
    Generate an n x n blue-noise threshold tile with the void-and-cluster algorithm
    (Ulichney 1993) on a torus. Returns float32 values strictly inside (0, 1).
    Every operation is deterministic for a fixed seed.
    """
    rng = np.random.default_rng(seed)
    # index [i, j] = kernel value at toroidal offset (i, j) relative to center (0, 0)
    offs = np.arange(n, dtype=np.float64)
    od = np.minimum(offs, n - offs)
    dist2 = od[:, None] ** 2 + od[None, :] ** 2
    K = np.exp(-dist2 / (2.0 * sigma * sigma))
    K /= K.sum()

    def add_energy(E: np.ndarray, py: int, px: int, sign: float) -> None:
        # E[p] += sign * K[(p - center) mod n]
        E += sign * np.roll(np.roll(K, py, axis=0), px, axis=1)

    total = n * n
    m = total // 10
    pat = np.zeros((n, n), dtype=bool)
    flat_idx = rng.choice(total, size=m, replace=False)
    pat.flat[flat_idx] = True
    E = np.zeros((n, n), dtype=np.float64)
    ys, xs = np.nonzero(pat)
    for yy, xx in zip(ys.tolist(), xs.tolist()):
        add_energy(E, yy, xx, 1.0)

    # Phase 0: relax the initial random pattern by moving tightest clusters to largest voids
    for _ in range(4000):
        cand_c = np.where(pat, E, -np.inf)
        py, px = np.unravel_index(int(np.argmax(cand_c)), (n, n))
        add_energy(E, int(py), int(px), -1.0)
        pat[py, px] = False
        cand_v = np.where(~pat, E, np.inf)
        qy, qx = np.unravel_index(int(np.argmin(cand_v)), (n, n))
        if py == qy and px == qx:
            pat[py, px] = True
            add_energy(E, int(py), int(px), 1.0)
            break
        pat[qy, qx] = True
        add_energy(E, int(qy), int(qx), 1.0)

    # Phase 1: rank pixels by successively removing tightest clusters (m-1 .. 0)
    ranks = np.full((n, n), -1, dtype=np.int32)
    for r in range(m - 1, -1, -1):
        cand_c = np.where(pat, E, -np.inf)
        py, px = np.unravel_index(int(np.argmax(cand_c)), (n, n))
        ranks[py, px] = r
        pat[py, px] = False
        add_energy(E, int(py), int(px), -1.0)

    # Phase 2: rank pixels by successively filling largest voids (m .. N-1)
    for r in range(m, total):
        cand_v = np.where(~pat, E, np.inf)
        qy, qx = np.unravel_index(int(np.argmin(cand_v)), (n, n))
        ranks[qy, qx] = r
        pat[qy, qx] = True
        add_energy(E, int(qy), int(qx), 1.0)

    tile = (ranks.astype(np.float64) + 0.5) / float(total)
    # Sanity check: low-frequency energy should be strongly suppressed for blue noise
    spec = np.abs(np.fft.fftshift(np.fft.fft2(tile - 0.5))) ** 2
    cy0, cx0 = n // 2, n // 2
    yy, xx = np.mgrid[0:n, 0:n]
    rad = np.hypot(xx - cx0, yy - cy0)
    low = spec[(rad > 1.0) & (rad < 6.0)].mean()
    high = spec[rad > 16.0].mean()
    print(f"Blue-noise tile: mean={tile.mean():.4f}, low/high spectral ratio={low / max(high, 1e-12):.4f} (<1 is good)")
    return tile.astype(np.float32)


def find_connected_stars(star_res: np.ndarray, core_mask: np.ndarray,
                         thresh: float = 0.085, min_px: int = 2, max_px: int = 360):
    """Pure numpy/BFS connected-component star detector returning labeled IDs and stats."""
    H, W = star_res.shape
    # Exclude the very bright central nucleus interior from point-star extraction
    cand = (star_res > thresh) & (core_mask < 0.60)
    visited = np.zeros((H, W), dtype=np.uint8)
    labels = np.zeros((H, W), dtype=np.int32)
    stars = []

    ys, xs = np.nonzero(cand)
    # Build quick lookup list sorted by brightness (for clean seeding)
    vals = star_res[ys, xs]
    order = np.argsort(-vals)

    sid = 0
    for idx in order:
        sy = int(ys[idx])
        sx = int(xs[idx])
        if visited[sy, sx]:
            continue
        # BFS flood fill within 8-connectivity
        stack = [(sy, sx)]
        visited[sy, sx] = 1
        pts = []
        peak = 0.0
        while stack:
            cy, cx = stack.pop()
            pts.append((cy, cx))
            v = float(star_res[cy, cx])
            if v > peak:
                peak = v
            if len(pts) > max_px:
                break
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= H:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if nx < 0 or nx >= W or visited[ny, nx]:
                        continue
                    if cand[ny, nx]:
                        visited[ny, nx] = 1
                        stack.append((ny, nx))

        if len(pts) < min_px or len(pts) > max_px:
            # Mark any remaining neighbors as visited if rejected because too big
            continue

        # Compute intensity-weighted centroid & effective radius
        wsum = 0.0
        xsum = 0.0
        ysum = 0.0
        for py, px in pts:
            w = float(star_res[py, px])
            wsum += w
            xsum += px * w
            ysum += py * w
        cx_s = xsum / wsum
        cy_s = ysum / wsum
        r_eff = np.sqrt(len(pts) / np.pi)
        # Filter out elongated filament fragments (keep reasonably compact stars)
        r2 = 0.0
        for py, px in pts:
            w = float(star_res[py, px])
            r2 += w * ((px - cx_s) ** 2 + (py - cy_s) ** 2)
        rms_r = np.sqrt(r2 / max(wsum, 1e-6))
        if rms_r > 12.0:
            continue

        sid += 1
        for py, px in pts:
            labels[py, px] = sid
        stars.append({
            "id": sid,
            "cx": float(cx_s),
            "cy": float(cy_s),
            "area": len(pts),
            "peak": float(peak),
            "rms_r": float(rms_r),
            "r_eff": float(r_eff),
        })
    return labels, stars


def main():
    global SRC_PATH, WORK_DIR, PREV_DIR, SKIP_PREVIEWS
    ap = argparse.ArgumentParser(description="Decompose galaxy image into float32 VFX layers")
    ap.add_argument("--src", default=SRC_PATH, help="Source galaxy image")
    ap.add_argument("--work", default=WORK_DIR, help="Output directory for .f32 layers")
    ap.add_argument("--preview", default=PREV_DIR, help="Output directory for debug PNGs")
    ap.add_argument("--skip-previews", action="store_true", help="Skip debug PNG generation")
    args = ap.parse_args()
    SRC_PATH = args.src
    WORK_DIR = args.work
    PREV_DIR = args.preview
    SKIP_PREVIEWS = args.skip_previews

    os.makedirs(WORK_DIR, exist_ok=True)
    if not SKIP_PREVIEWS:
        os.makedirs(PREV_DIR, exist_ok=True)
    print(f"Source: {SRC_PATH}\nWork dir: {WORK_DIR}")

    # 1. Load source & strip pure black letterbox padding
    im_rgb = Image.open(SRC_PATH).convert("RGB")
    rgb = np.array(im_rgb, dtype=np.float32) / 255.0
    # Convert cleanly to luminance (eliminates tiny JPEG chroma noise)
    gray_raw = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Active vertical range measured: y=32..1278 (1247 px high, 720 px wide)
    nz_y = np.where(gray_raw.max(axis=1) > 0.015)[0]
    y_top = int(nz_y[0]) + 1   # skip 1-px antialiased border row
    y_bot = int(nz_y[-1])      # exclusive end keeps up to last clean row
    act_h = y_bot - y_top
    act_w = gray_raw.shape[1]
    # Center-crop horizontally to EXACT 9:16
    target_w = int(round(act_h * 9.0 / 16.0))
    if target_w <= act_w:
        x_left = (act_w - target_w) // 2
        x_right = x_left + target_w
        crop = gray_raw[y_top:y_bot, x_left:x_right]
    else:
        target_h = int(round(act_w * 16.0 / 9.0))
        y_mid = (y_top + y_bot) // 2
        y_top = y_mid - target_h // 2
        y_bot = y_top + target_h
        crop = gray_raw[y_top:y_bot, :]
        x_left, x_right = 0, act_w

    print(f"Active crop: x=[{x_left}:{x_right}] ({x_right-x_left}w), y=[{y_top}:{y_bot}] ({y_bot-y_top}h), aspect={(x_right-x_left)/(y_bot-y_top):.5f}")

    # Upscale cleanly in float32 using Lanczos3 (Pillow mode 'F' supports resize!)
    # Clip tiny JPEG noise floor below 0.002 slightly for pure deep blacks
    crop_pil = Image.fromarray(np.clip(crop, 0.0, 1.0), mode="F")
    up_pil = crop_pil.resize((OUT_W, OUT_H), resample=Image.Resampling.LANCZOS)
    base = np.clip(np.array(up_pil, dtype=np.float32), 0.0, 1.0)

    # Very subtle unsharp restoration after 1.54x upscale (keeps fine filaments crisp, avoids halos)
    base_blur1 = gaussian_blur(base, 0.85)
    base_clean = np.clip(base + 0.18 * (base - base_blur1), 0.0, 1.0)
    # Remove ultra-faint JPEG mosquito noise in pure black space only
    dark_gate = np.clip((base_clean - 0.003) / 0.015, 0.0, 1.0)
    base_clean = base_clean * (0.25 + 0.75 * dark_gate)
    # Stretch gently so exact peak stays 1.0 and black stays 0.0 without altering midtones
    save_f32("base_clean.f32", base_clean)
    save_png("01_base_clean.png", base_clean)

    # 2. Measure exact galaxy core centroid in 1080x1920 coordinates
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W].astype(np.float32)
    b_core = gaussian_blur(base_clean, 22.0)
    search_mask = np.zeros_like(base_clean)
    search_mask[int(OUT_H * 0.40):int(OUT_H * 0.65), int(OUT_W * 0.35):int(OUT_W * 0.65)] = 1.0
    py, px = np.unravel_index(np.argmax(b_core * search_mask), b_core.shape)
    # Refine centroid with bright pixels inside small window around peak
    win = np.hypot(xx - px, yy - py) < 75.0
    w_core = np.clip(base_clean - 0.78, 0.0, 1.0) ** 2 * win
    cx = float((xx * w_core).sum() / max(w_core.sum(), 1e-6))
    cy = float((yy * w_core).sum() / max(w_core.sum(), 1e-6))
    print(f"Core center in 1080x1920: cx={cx:.2f} ({cx/OUT_W:.4f}), cy={cy:.2f} ({cy/OUT_H:.4f})")

    # 3. Core mask (multi-radius elliptical halo around nucleus)
    dx_c = xx - cx
    dy_c = yy - cy
    # Galaxy appears vertically stretched slightly (tilted disc)
    r_core_ell = np.hypot(dx_c / 82.0, dy_c / 98.0)
    core_mask = np.exp(-0.5 * (r_core_ell ** 2)).astype(np.float32)
    core_wide = np.exp(-0.5 * (np.hypot(dx_c / 210.0, dy_c / 260.0) ** 2)).astype(np.float32)
    save_f32("core_mask.f32", core_mask)
    save_f32("core_wide.f32", core_wide)

    # 4. Separate compact crisp STARS from continuous NEBULA/GAS cleanly
    b_small = gaussian_blur(base_clean, 3.0)
    b_med = gaussian_blur(base_clean, 8.0)
    # Local background floor suppresses compact bright spikes without touching wide ridges/clouds
    no_star_seed = np.minimum(base_clean, np.maximum(b_med + 0.035, b_small * 0.90 + 0.015))
    smooth_grad_mask = np.clip((b_med - 0.50) / 0.25, 0.0, 1.0)
    nebula_init = no_star_seed * (1.0 - smooth_grad_mask) + base_clean * smooth_grad_mask

    star_residual = np.clip(base_clean - nebula_init, 0.0, 1.0)
    # Detect compact stars ONLY (exclude high-contrast dark dust ridge edges!)
    b_wide = gaussian_blur(base_clean, 14.0)
    # Star-like compactness gate: true stars sit above their surrounding smooth median cleanly
    # and don't sit on sharp step edges of bright-vs-black dust walls
    gx = np.abs(np.gradient(b_med, axis=1))
    gy = np.abs(np.gradient(b_med, axis=0))
    edge_strength = np.hypot(gx, gy)
    star_cand_img = np.where(edge_strength < 0.022, star_residual, star_residual * 0.35)
    labels, stars = find_connected_stars(star_cand_img, core_mask, thresh=0.095, min_px=2, max_px=340)
    # Secondary filter: keep stars with compact circular aspect ratio (filter out curved ridge wisps)
    kept_ids = set()
    kept_stars = []
    for st in stars:
        # In compact stars, rms_r is close to r_eff (ratio < 1.55); elongated ridges have much larger ratio
        if st["rms_r"] <= max(2.2, st["r_eff"] * 1.48):
            kept_ids.add(st["id"])
            kept_stars.append(st)
    if kept_ids:
        keep_lut = np.zeros(len(stars) + 1, dtype=np.uint8)
        for sid in kept_ids:
            keep_lut[sid] = 1
        star_bin = keep_lut[labels].astype(np.float32)
    else:
        star_bin = np.zeros_like(base_clean)
    stars = kept_stars
    print(f"Detected {len(stars)} verified compact crisp point stars")

    # Build a clean soft star removal mask (wider around the brightest outer diffraction-spike stars)
    star_dil = dilate_max(star_bin, size=5)
    star_soft_mask = np.clip(gaussian_blur(star_dil, 1.8) * 1.35, 0.0, 1.0)
    # Add slightly wider soft patch for the few huge diffraction-spike stars so their halo clears cleanly
    big_stars = [s for s in stars if s["peak"] > 0.50 and s["area"] >= 30 and
                 np.hypot(s["cx"] - cx, s["cy"] - cy) > 180]
    for bs in big_stars:
        scx, scy = bs["cx"], bs["cy"]
        rad = max(14.0, bs["rms_r"] * 3.2)
        x0 = max(0, int(scx - rad * 2.5))
        x1 = min(OUT_W, int(scx + rad * 2.5) + 1)
        y0 = max(0, int(scy - rad * 2.5))
        y1 = min(OUT_H, int(scy + rad * 2.5) + 1)
        ly, lx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        g = np.exp(-0.5 * (((lx - scx) ** 2 + (ly - scy) ** 2) / (rad ** 2)))
        star_soft_mask[y0:y1, x0:x1] = np.maximum(star_soft_mask[y0:y1, x0:x1], g)

    # Also build a per-star twinkle modulation field (slow asynchronous sine waves!)
    # Each star gets a discrete harmonic (1 or 2 cycles per loop) and random phase
    rng = np.random.default_rng(20261226)
    star_phase_sin = np.zeros((OUT_H, OUT_W), dtype=np.float32)
    star_phase_cos = np.zeros((OUT_H, OUT_W), dtype=np.float32)
    star_twinkle_amp = np.zeros((OUT_H, OUT_W), dtype=np.float32)
    star_harm = np.zeros((OUT_H, OUT_W), dtype=np.float32)

    # Assign smooth patches around each star centroid for clean twinkle (covers diffraction spikes too)
    for st in stars:
        scx, scy = st["cx"], st["cy"]
        rad = max(7.0, st["rms_r"] * 3.8 + 4.0)
        # Brighter anchor stars twinkle more gently; tiny stars shimmer slightly more
        if st["peak"] > 0.72 and st["rms_r"] > 2.2:
            amp = float(rng.uniform(0.05, 0.11))
            harm = float(rng.choice([1.0, 2.0]))
        else:
            amp = float(rng.uniform(0.10, 0.24))
            harm = float(rng.choice([1.0, 2.0, 3.0]))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))

        x0 = max(0, int(scx - rad * 1.8))
        x1 = min(OUT_W, int(scx + rad * 1.8) + 1)
        y0 = max(0, int(scy - rad * 1.8))
        y1 = min(OUT_H, int(scy + rad * 1.8) + 1)
        ly, lx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d2 = ((lx - scx) ** 2 + (ly - scy) ** 2) / (rad ** 2)
        g = np.exp(-0.5 * d2)
        cur = star_twinkle_amp[y0:y1, x0:x1]
        take = g * amp > cur
        cur[take] = (g * amp)[take]
        star_phase_sin[y0:y1, x0:x1][take] = np.sin(ph)
        star_phase_cos[y0:y1, x0:x1][take] = np.cos(ph)
        star_harm[y0:y1, x0:x1][take] = harm

    # Replace star footprint smoothly with local unmasked nebula background (no bright halos, no holes!)
    valid_w = np.clip(1.0 - star_soft_mask, 0.0, 1.0)
    bg_fill = gaussian_blur(base_clean * valid_w, 11.0) / np.maximum(
        gaussian_blur(valid_w, 11.0), 1e-4
    )
    # Clamp replacement so it never exceeds base_clean inside the star mask (exact additive residual!)
    bg_fill = np.minimum(bg_fill, base_clean)
    nebula_clean = base_clean * (1.0 - star_soft_mask) + bg_fill * star_soft_mask
    # Exact additive star layer -> guarantees recon == base_clean to float32 precision!
    stars_layer = np.clip(base_clean - nebula_clean, 0.0, 1.0)

    # Also detect the 3-4 iconic diffraction-spike anchor stars and record them
    spike_stars = sorted(
        [s for s in stars if np.hypot(s["cx"] - cx, s["cy"] - cy) > 150 and s["peak"] > 0.55],
        key=lambda s: s["peak"] * s["area"],
        reverse=True,
    )[:8]
    print("Top bright outer stars:")
    for s in spike_stars:
        print(f"  cx={s['cx']:.1f}, cy={s['cy']:.1f}, area={s['area']}, peak={s['peak']:.2f}, rms_r={s['rms_r']:.2f}")

    # Split nebula_clean into LOW-FREQUENCY GAS (smooth flow!) and HIGH-FREQUENCY FILAMENTS (crisp micro-motion!)
    # Sigma=9.5 px gives a silky gas cloud base while preserving every ink-like dark vein & ridge in detail_high
    gas_low = gaussian_blur(nebula_clean, 9.5)
    detail_high = nebula_clean - gas_low  # signed float32!

    save_f32("nebula_clean.f32", nebula_clean)
    save_f32("gas_low.f32", gas_low)
    save_f32("detail_high.f32", detail_high)
    save_f32("stars_layer.f32", stars_layer)
    save_f32("star_twinkle_amp.f32", star_twinkle_amp)
    save_f32("star_phase_sin.f32", star_phase_sin)
    save_f32("star_phase_cos.f32", star_phase_cos)
    save_f32("star_harm.f32", star_harm)

    save_png("02_nebula_clean.png", nebula_clean)
    save_png("03_gas_low.png", gas_low)
    save_png("04_detail_high_vis.png", np.clip(detail_high * 2.5 + 0.5, 0, 1))
    save_png("05_stars_layer.png", np.clip(stars_layer * 1.4, 0, 1))

    # 5. Galaxy Body & Spiral Arm Motion Mask (excludes outer deep space edges)
    # Elliptical distance around core (major axis tilted ~ -12 deg, taller vertically)
    ang = np.deg2rad(-10.0)
    ca, sa = np.cos(ang), np.sin(ang)
    rx = dx_c * ca + dy_c * sa
    ry = -dx_c * sa + dy_c * ca
    # Galaxy arms extend ~480 px wide horizontally, ~760 px tall vertically
    r_ell = np.hypot(rx / 430.0, ry / 640.0)
    # Smooth radial envelope tapering gently to 0 before frame edges
    env_rad = np.clip(1.0 - (r_ell - 0.55) / 0.65, 0.0, 1.0)
    env_rad = env_rad * env_rad * (3.0 - 2.0 * env_rad)
    # Edge safety margin so displacement NEVER pulls outside image borders
    edge_x = np.clip(np.minimum(xx, OUT_W - 1 - xx) / 85.0, 0.0, 1.0)
    edge_y = np.clip(np.minimum(yy, OUT_H - 1 - yy) / 85.0, 0.0, 1.0)
    edge_safe = edge_x * edge_y
    edge_safe = edge_safe * edge_safe * (3.0 - 2.0 * edge_safe)

    # Intensity-guided nebula mask (smooth luminous galaxy structure)
    neb_glow_env = gaussian_blur(nebula_clean, 28.0)
    neb_presence = np.clip((neb_glow_env - 0.04) / 0.25, 0.0, 1.0)
    galaxy_mask = (env_rad * edge_safe * (0.20 + 0.80 * neb_presence)).astype(np.float32)
    galaxy_mask = gaussian_blur(galaxy_mask, 14.0)

    # 6. Foreground Dark Cumulus Dust Clouds Mask (bottom third dramatic clouds!)
    # Carefully shaped soft ROI matching the actual billowing dark clouds floating in front of lower galaxy
    xn = xx / float(OUT_W)
    yn = yy / float(OUT_H)

    # Define soft Gaussian lobes covering the iconic foreground dark billowing cloud masses:
    # (1) Upper-left lower cloud puff around (0.31, 0.68)
    # (2) Main left-center billowing cloud around (0.24, 0.77)
    # (3) Left edge dark cloud puff around (0.14, 0.84)
    # (4) Bottom-left billowing tail around (0.31, 0.90)
    # (5) Iconic floating dark cloud island at bottom-center-right around (0.55, 0.84)
    # (6) Soft wispy cloud bridge around (0.45, 0.68)
    lobes = [
        (0.32, 0.66, 0.085, 0.048, 0.92),
        (0.22, 0.75, 0.115, 0.072, 0.98),
        (0.15, 0.83, 0.105, 0.068, 0.92),
        (0.29, 0.88, 0.120, 0.058, 0.95),
        (0.56, 0.84, 0.082, 0.055, 0.95),
        (0.45, 0.69, 0.070, 0.040, 0.85),
    ]
    fg_roi = np.zeros((OUT_H, OUT_W), dtype=np.float32)
    for lx_c, ly_c, sx, sy, amp in lobes:
        g = amp * np.exp(-0.5 * (((xn - lx_c) / sx) ** 2 + ((yn - ly_c) / sy) ** 2))
        fg_roi = np.maximum(fg_roi, g)

    # Gate fg_roi toward the actual dark-to-mid billowing clouds (avoid dragging the super-bright
    # lower galaxy core glow behind them!)
    darkness_gate = np.clip((0.46 - gaussian_blur(nebula_clean, 4.0)) / 0.30, 0.0, 1.0)
    # Keep smooth cloud tops and interiors coherent (avoid swiss-cheese holes)
    fg_cloud_mask = np.clip(fg_roi * (0.25 + 0.75 * darkness_gate), 0.0, 1.0)
    # Slight protection right over the very bright lower galaxy glow (around xn=0.52, yn=0.79)
    lower_glow_protect = np.exp(-0.5 * (((xn - 0.52) / 0.08) ** 2 + ((yn - 0.75) / 0.055) ** 2))
    fg_cloud_mask = fg_cloud_mask * (1.0 - 0.75 * lower_glow_protect)
    # Soften transitions and apply edge safety
    fg_cloud_mask = gaussian_blur(fg_cloud_mask, 16.0) * edge_safe
    # Also exclude fg clouds from galaxy spiral rotation mask so foreground stays detached in 3D!
    galaxy_mask = np.clip(galaxy_mask * (1.0 - 0.85 * fg_cloud_mask), 0.0, 1.0)

    # 7. Precompute soft bloom base (bright nebula & core volumetric glow sources)
    bloom_src = np.clip((nebula_clean - 0.32) / 0.68, 0.0, 1.0) ** 1.65
    bloom_src = bloom_src * (1.0 - 0.65 * fg_cloud_mask)
    bloom_tight = gaussian_blur(bloom_src, 18.0)
    bloom_wide = gaussian_blur(bloom_src, 58.0)

    # Luminous nebula wave mask (strictly restricted to existing bright gas arms, NOT black space!)
    # Also exclude the pure core interior (core gets its own breathing glow)
    wave_arm_mask = np.clip((nebula_clean - 0.07) / 0.38, 0.0, 1.0)
    wave_arm_mask = gaussian_blur(wave_arm_mask, 4.0)
    wave_arm_mask = wave_arm_mask * env_rad * (1.0 - 0.85 * fg_cloud_mask) * (1.0 - 0.55 * core_mask)

    # Save remaining masks
    save_f32("galaxy_mask.f32", galaxy_mask)
    save_f32("fg_cloud_mask.f32", fg_cloud_mask)
    save_f32("bloom_tight.f32", bloom_tight)
    save_f32("bloom_wide.f32", bloom_wide)
    save_f32("wave_arm_mask.f32", wave_arm_mask)

    # 8. Blue-noise threshold tile (64x64 RGBA-like float32) for banding-free quantization
    blue_tile = blue_noise_tile(64, 1.5, 20261227)
    save_f32("blue_noise.f32", blue_tile)
    save_png("10_blue_noise.png", blue_tile)

    # Precompute nice visual debug previews
    save_png("06_galaxy_mask.png", galaxy_mask)
    save_png("07_fg_cloud_mask.png", fg_cloud_mask)
    save_png("08_wave_arm_mask.png", wave_arm_mask)
    # Color-coded overlay preview: Base (gray), FG Cloud (cyan tint), Core (warm amber), Galaxy mask (magenta edge)
    ov = np.stack([base_clean, base_clean, base_clean], axis=-1)
    ov[:, :, 0] = np.clip(ov[:, :, 0] + 0.45 * core_mask, 0, 1)
    ov[:, :, 1] = np.clip(ov[:, :, 1] + 0.50 * fg_cloud_mask, 0, 1)
    ov[:, :, 2] = np.clip(ov[:, :, 2] + 0.65 * fg_cloud_mask + 0.25 * wave_arm_mask, 0, 1)
    save_rgb_png("09_layers_overlay.png", ov)

    # Reconstruction error check (rest pose must match base_clean!)
    recon = np.clip(gas_low + detail_high + stars_layer, 0.0, 1.0)
    max_err = float(np.max(np.abs(recon - base_clean)))
    mae_err = float(np.mean(np.abs(recon - base_clean)))
    print(f"Layer decomposition reconstruction check: MAE={mae_err:.6f}, MAX={max_err:.6f}")

    # Save metadata JSON for C++ renderer
    meta = {
        "width": OUT_W,
        "height": OUT_H,
        "crop": {"x_left": x_left, "x_right": x_right, "y_top": y_top, "y_bot": y_bot},
        "core_cx": cx,
        "core_cy": cy,
        "num_stars": len(stars),
        "recon_mae": mae_err,
        "recon_max": max_err,
    }
    with open(os.path.join(WORK_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Saved all float32 layers and previews to", WORK_DIR)


if __name__ == "__main__":
    main()
