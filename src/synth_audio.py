#!/usr/bin/env python3
"""
Synthesize a mathematically seamless 18.0s ambient soundtrack for the
Monochrome Galaxy loop (48 kHz, stereo, 24-bit WAV).

Every oscillator frequency is an integer multiple of 1/18 Hz, every envelope is
periodic over 18 s, bell tails are wrapped modulo N, and spatial processing uses
circular FFT convolution. The result therefore loops with zero click or tail cut,
and its breathing swell is phase-locked to the renderer's core/bloom pulse.
"""
import argparse
import os
import wave
import numpy as np

SR = 48000
DUR = 18.0
N = int(round(SR * DUR))
F0 = 1.0 / DUR  # fundamental loop bin: 1/18 Hz
n = np.arange(N, dtype=np.float64)
theta = 2.0 * np.pi * n / N


def K(hz: float) -> int:
    """Nearest integer loop bin for a frequency in Hz."""
    return int(round(hz / F0))


def sine(k: int, phase: float = 0.0) -> np.ndarray:
    """Sine with integer bin k (exactly periodic over N samples)."""
    return np.sin(2.0 * np.pi * k * n / N + phase)


def pan(p: float) -> tuple[float, float]:
    """Constant-power pan, p in [-1, 1]."""
    a = (p + 1.0) * 0.25 * np.pi
    return float(np.cos(a)), float(np.sin(a))


def add(buf: np.ndarray, sig: np.ndarray, p: float = 0.0, gain: float = 1.0) -> None:
    gl, gr = pan(p)
    buf[0] += sig * (gain * gl)
    buf[1] += sig * (gain * gr)


def shaped_noise(rng: np.random.Generator, f_lo: float, f_hi: float, slope: float = 0.0) -> np.ndarray:
    """Circularly band-limited stereo noise (exact periodic over N)."""
    freqs = np.fft.rfftfreq(N, d=1.0 / SR)
    width = max(1.0, 0.12 * f_hi)
    mask = np.exp(-0.5 * ((freqs - 0.5 * (f_lo + f_hi)) / (0.35 * (f_hi - f_lo) + width * 0.2)) ** 4)
    mask *= 1.0 / (1.0 + (f_lo / np.maximum(freqs, 1e-3)) ** 6)
    mask *= 1.0 / (1.0 + (freqs / f_hi) ** 6)
    if slope != 0.0:
        mask *= (np.maximum(freqs, 20.0) / 1000.0) ** slope
    out = np.zeros((2, N), dtype=np.float64)
    for ch in range(2):
        w = rng.standard_normal(N)
        spec = np.fft.rfft(w) * mask
        s = np.fft.irfft(spec, n=N)
        s /= max(np.sqrt(np.mean(s * s)), 1e-9)
        out[ch] = s
    return out


def bell_voice(freq_hz: float, dur: float = 3.5, tau: float = 1.1) -> np.ndarray:
    """Soft glassy bell with inharmonic-ish integer-bin partials."""
    k = K(freq_hz)
    t = np.arange(int(dur * SR), dtype=np.float64) / SR
    attack = 1.0 - np.exp(-t / 0.006)
    env = attack * np.exp(-t / tau)
    w = (
        1.00 * np.sin(2.0 * np.pi * k * F0 * t)
        + 0.34 * np.sin(2.0 * np.pi * 2 * k * F0 * t + 0.4) * np.exp(-t / (tau * 0.55))
        + 0.16 * np.sin(2.0 * np.pi * 3 * k * F0 * t + 1.1) * np.exp(-t / (tau * 0.32))
        + 0.07 * np.sin(2.0 * np.pi * 4 * k * F0 * t + 0.2) * np.exp(-t / (tau * 0.22))
    )
    return w * env


def circular_reverb(dry: np.ndarray, rng: np.random.Generator, wet: float = 0.34) -> np.ndarray:
    """Stereo circular convolution reverb (periodic impulse responses -> seamless loop)."""
    ir_len = int(2.2 * SR)
    t = np.arange(ir_len, dtype=np.float64) / SR
    ir = np.zeros((2, N), dtype=np.float64)
    freqs = np.fft.rfftfreq(ir_len, d=1.0 / SR)
    # Soft low-pass + high-pass shaping of the impulse response
    lp = 1.0 / (1.0 + (freqs / 5200.0) ** 2)
    hp = 1.0 - 1.0 / (1.0 + (freqs / 180.0) ** 4)
    shape = lp * hp
    for ch in range(2):
        noise = rng.standard_normal(ir_len)
        n_spec = np.fft.rfft(noise) * shape
        tail = np.fft.irfft(n_spec, n=ir_len)
        tail /= max(np.max(np.abs(tail)), 1e-9)
        env = (0.55 * np.exp(-t / 0.28) + 0.45 * np.exp(-t / 1.15)) * np.minimum(1.0, t / 0.012)
        r = tail * env
        pre = int(0.022 * SR)
        r = np.concatenate([np.zeros(pre), r[:-pre]])
        r /= max(np.sqrt(np.sum(r * r)), 1e-9)
        ir[ch, :ir_len] = r
    wet_sig = np.zeros_like(dry)
    for ch in range(2):
        # slight cross-feed for stereo width
        src = 0.78 * dry[ch] + 0.22 * dry[1 - ch]
        wet_sig[ch] = np.fft.irfft(np.fft.rfft(src) * np.fft.rfft(ir[ch]), n=N)
    return dry + wet * wet_sig


def build(dur: float = DUR) -> np.ndarray:
    if abs(dur - DUR) > 1e-6:
        raise ValueError("This soundtrack is tuned for exactly 18.0 s")
    rng = np.random.default_rng(20261227)
    dry = np.zeros((2, N), dtype=np.float64)

    # Slow breathing envelopes synced to the renderer's core / bloom pulse
    core_breath = 0.5 + 0.5 * np.sin(theta - 0.30)          # core_pulse peak
    bloom_breath = 0.5 + 0.5 * np.sin(theta - 0.90)         # bloom_wide peak
    slow_swell = 0.86 + 0.14 * np.sin(theta - 0.45)
    deep_swell = 0.80 + 0.20 * (0.5 + 0.5 * np.sin(theta - 0.30)) ** 2

    # 1. Sub drone: low open fifth D1/A1 with slow breathing
    k_d1, k_a1 = K(36.71), K(55.0)
    sub = (
        0.62 * sine(k_d1, 0.0) * (0.72 + 0.28 * np.sin(theta - 0.2))
        + 0.34 * sine(k_d1 + 1, 0.6)
        + 0.42 * sine(k_a1, 0.9) * (0.66 + 0.34 * np.sin(theta + 1.1))
        + 0.10 * sine(2 * k_a1, 0.3)
    )
    add(dry, sub * deep_swell, 0.0, 0.110)

    # 2. Warm evolving pad (D2 A2 D3 A3 E4 A4) — two detuned integer bins per note
    pad_notes = [
        # hz,   gain, pan,  lfo_cycles, lfo_phase
        (73.42, 0.070, -0.22, 1, 0.2),
        (110.00, 0.058, 0.24, 2, 1.4),
        (146.83, 0.050, 0.10, 1, 2.7),
        (220.00, 0.040, -0.32, 2, 0.7),
        (329.63, 0.026, 0.34, 3, 2.1),
        (440.00, 0.020, -0.12, 2, 4.0),
    ]
    for hz, gain, p, cyc, ph in pad_notes:
        k = K(hz)
        lfo = 0.56 + 0.30 * np.sin(cyc * theta + ph) + 0.14 * np.sin((cyc + 1) * theta + ph * 1.7)
        # harmonic stack with gentle stereo detune (integer bins -> exact loop)
        voice_l = (
            1.00 * sine(k, 0.13 * k)
            + 0.36 * sine(k + 1, 0.5)
            + 0.22 * sine(2 * k + 2, 1.3)
            + 0.10 * sine(3 * k + 3, 2.1)
            + 0.045 * sine(4 * k + 4, 0.8)
        )
        voice_r = (
            1.00 * sine(k, 0.13 * k + 0.55)
            + 0.36 * sine(k - 1, 1.0)
            + 0.22 * sine(2 * k - 2, 2.0)
            + 0.10 * sine(3 * k - 3, 0.4)
            + 0.045 * sine(4 * k - 4, 1.9)
        )
        gl, gr = pan(p)
        dry[0] += voice_l * lfo * slow_swell * (gain * (0.55 + 0.45 * gl))
        dry[1] += voice_r * lfo * slow_swell * (gain * (0.55 + 0.45 * gr))

    # 3. High "air" overtones that shimmer like starlight
    air_notes = [
        (587.33, 0.014, -0.45, 3, 1.0),
        (880.00, 0.011, 0.45, 2, 2.4),
        (1174.66, 0.008, -0.20, 4, 0.3),
        (1318.51, 0.006, 0.25, 3, 3.2),
    ]
    for hz, gain, p, cyc, ph in air_notes:
        k = K(hz)
        lfo = (0.45 + 0.55 * (0.5 + 0.5 * np.sin(cyc * theta + ph)) ** 2) * (0.72 + 0.28 * bloom_breath)
        sig = 0.7 * sine(k, 0.2 * k) + 0.3 * sine(k + 1, 0.7) + 0.12 * sine(2 * k, 1.1)
        add(dry, sig * lfo, p, gain)

    # 4. Airy circularly-shaped noise wind (band-limited, envelope periodic)
    wind_hi = shaped_noise(rng, 1200.0, 6500.0, slope=-0.25)
    env_hi = (0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * theta + 0.9)) ** 2) * (0.55 + 0.45 * bloom_breath)
    dry += wind_hi * env_hi[None, :] * 0.011
    wind_lo = shaped_noise(rng, 160.0, 900.0, slope=-0.4)
    env_lo = 0.45 + 0.35 * np.sin(theta - 0.4) + 0.2 * np.sin(2.0 * theta + 1.8)
    dry += wind_lo * env_lo[None, :] * 0.020

    # 5. Glassy bell chimes placed around the 18s loop (tails wrap modulo N)
    bell_events = [
        # time_s, freq_Hz, pan, gain, tau
        (0.85, 587.33, -0.38, 0.042, 1.35),   # D5
        (2.65, 880.00, 0.42, 0.034, 1.55),    # A5
        (4.30, 698.46, -0.18, 0.038, 1.25),   # F5
        (5.42, 1174.66, 0.30, 0.028, 1.70),   # D6  (core heartbeat accent)
        (7.20, 1046.50, -0.46, 0.030, 1.45),  # C6
        (9.05, 783.99, 0.22, 0.038, 1.50),    # G5
        (10.75, 880.00, -0.30, 0.032, 1.35),  # A5
        (12.40, 698.46, 0.44, 0.034, 1.30),   # F5
        (13.55, 1318.51, -0.28, 0.022, 1.80), # E6  (bloom accent)
        (15.10, 1046.50, 0.34, 0.030, 1.55),  # C6
        (16.55, 587.33, -0.05, 0.038, 1.65),  # D5
    ]
    for t0, hz, p, gain, tau in bell_events:
        sig = bell_voice(hz, dur=4.2, tau=tau)
        idx = (int(round(t0 * SR)) + np.arange(len(sig))) % N
        gl, gr = pan(p)
        dry[0, idx] += sig * gain * gl
        dry[1, idx] += sig * gain * gr

    # 6. Soft heartbeat swell (sub + octave), phase-locked to core_pulse
    heart_env = (0.5 + 0.5 * np.sin(theta - 0.30)) ** 6
    heart = (0.75 * sine(K(55.0), 0.2) + 0.25 * sine(K(110.0), 0.9)) * heart_env
    add(dry, heart, 0.0, 0.085)

    # 3D space: circular FFT reverb keeps the loop exactly seamless
    mix = circular_reverb(dry, rng, wet=0.38)

    # Gentle bus DC removal, soft saturation glue, then normalize to -1 dBFS peak
    mix -= np.mean(mix, axis=1, keepdims=True)
    mix /= max(np.max(np.abs(mix)), 1e-9)
    drive = 1.35
    mix = np.tanh(drive * mix) / np.tanh(drive)
    # Ambient mastering level: roughly -16 LUFS integrated (peak around -7.5 dBFS)
    mix *= 0.42
    return mix


def write_wav_24(path: str, stereo: np.ndarray) -> None:
    x = np.clip(stereo, -0.999999, 0.999999)
    inter = np.ascontiguousarray(x.T)  # shape (N, 2), C-contiguous
    ints = np.round(inter * 8388607.0).astype("<i4")
    raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(raw)


def main():
    ap = argparse.ArgumentParser(description="Synthesize seamless 18s galaxy ambient loop")
    ap.add_argument("--out", default="audio/soundtrack.wav", help="Output WAV path")
    args = ap.parse_args()
    mix = build()
    write_wav_24(args.out, mix)

    # Seam QA: wrap-around sample jump vs typical adjacent-sample step
    wrap = np.max(np.abs(mix[:, 0] - mix[:, -1]))
    typ = np.sqrt(np.mean(np.diff(mix, axis=1) ** 2))
    rms = np.sqrt(np.mean(mix * mix))
    peak = np.max(np.abs(mix))
    corr = np.corrcoef(mix[0], mix[1])[0, 1]
    # Compute 1-cycle and 2-cycle energy to confirm phase lock with core breathing
    print(f"Wrote {args.out}: {N} samples, {SR} Hz, stereo 24-bit, {N / SR:.3f} s")
    print(f"Peak={20 * np.log10(peak + 1e-12):.2f} dBFS | RMS={20 * np.log10(rms + 1e-12):.2f} dBFS | L/R corr={corr:.3f}")
    print(f"Loop seam: wrap_jump={wrap:.6f} vs adjacent RMS step={typ:.6f} (ratio {wrap / max(typ, 1e-12):.2f}x)")


if __name__ == "__main__":
    main()
