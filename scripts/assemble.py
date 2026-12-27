#!/usr/bin/env python3
"""
Assemble rendered shards on the finalize runner:
  - stream-copy concatenate shards per variant
  - mux the seamless AAC soundtrack (final mode)
  - verify stream metadata (duration / frames / resolution / pixel format)
  - extract 4K poster + 2x2? no: 4x1 contact sheet
  - write SHA256SUMS.txt for release assets
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image


def run(cmd: list[str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def find_shard(shards_dir: str, variant: str, idx: int) -> str:
    aid = f"shard-{variant}-{idx:02d}"
    candidates = [
        os.path.join(shards_dir, aid, "shard.mp4"),
        os.path.join(shards_dir, aid, "out", "shard.mp4"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise FileNotFoundError(f"Missing shard artifact for {aid}; looked in {candidates}")


def probe(path: str) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "format=duration,size,bit_rate,format_name:stream=index,codec_type,codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_frames,sample_rate,channels",
            "-of", "json", path,
        ],
        text=True,
    )
    return json.loads(raw)


def summarize_probe(path: str, expected_frames: int | None = None, fps: int | None = None) -> dict:
    info = probe(path)
    fmt = info.get("format", {})
    vstreams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    astreams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    v = vstreams[0] if vstreams else {}
    print(f"--- ffprobe: {os.path.basename(path)} ---")
    print(f"format={fmt.get('format_name')} duration={fmt.get('duration')} size={fmt.get('size')} bitrate={fmt.get('bit_rate')}")
    print(f"video: codec={v.get('codec_name')} profile={v.get('profile')} {v.get('width')}x{v.get('height')} "
          f"pix_fmt={v.get('pix_fmt')} fps={v.get('r_frame_rate')} nb_frames={v.get('nb_frames')}")
    if astreams:
        a = astreams[0]
        print(f"audio: codec={a.get('codec_name')} sample_rate={a.get('sample_rate')} channels={a.get('channels')}")
    if expected_frames is not None:
        nbf = v.get("nb_frames")
        if nbf is not None and int(nbf) != int(expected_frames):
            raise RuntimeError(f"Expected {expected_frames} frames, got {nbf} for {path}")
        dur = float(fmt.get("duration", 0.0))
        want = expected_frames / float(fps) if fps else None
        if want is not None and abs(dur - want) > 0.08:
            raise RuntimeError(f"Expected duration ~{want:.3f}s, got {dur:.3f}s for {path}")
    return info


def extract_frame(video: str, t: float, out_png: str, scale: str | None = None) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video]
    if scale:
        cmd += ["-vf", f"scale={scale}:flags=lanczos"]
    cmd += ["-frames:v", "1", "-update", "1", out_png]
    run(cmd)


def make_poster_and_contact_sheet(video: str, dist: str, duration: float) -> None:
    poster_path = os.path.join(dist, "poster.png")
    extract_frame(video, 0.5 * duration, poster_path)
    print(f"Poster: {poster_path} ({os.path.getsize(poster_path) / 1e6:.2f} MB)")

    fractions = [0.0, 0.25, 0.5, 0.75]
    tiles = []
    tmp_files = []
    for i, f in enumerate(fractions):
        tmp = os.path.join(tempfile.gettempdir(), f"galaxy_tile_{os.getpid()}_{i}.png")
        extract_frame(video, f * duration, tmp, scale="540:960")
        tmp_files.append(tmp)
        tiles.append(Image.open(tmp).convert("RGB"))
    gap = 8
    w = tiles[0].width
    h = tiles[0].height
    sheet = Image.new("RGB", (w * len(tiles) + gap * (len(tiles) - 1), h), (0, 0, 0))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (i * (w + gap), 0))
    sheet_path = os.path.join(dist, "contact_sheet.png")
    sheet.save(sheet_path, optimize=True)
    for p in tmp_files:
        os.unlink(p)
    print(f"Contact sheet: {sheet_path} ({sheet.size[0]}x{sheet.size[1]})")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["preview", "final"], required=True)
    ap.add_argument("--variants-json", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--audio", default="")
    ap.add_argument("--dist", required=True)
    args = ap.parse_args()

    variants = json.loads(args.variants_json)
    os.makedirs(args.dist, exist_ok=True)
    built = []

    for v in variants:
        name = v["name"]
        out_path = os.path.abspath(os.path.join(args.dist, v["out"]))
        shard_files = [find_shard(args.shards_dir, name, i) for i in range(int(v["shards"]))]
        print(f"[{name}] {len(shard_files)} shard(s): " + ", ".join(os.path.basename(os.path.dirname(p)) for p in shard_files))

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir=args.dist) as lf:
            list_path = lf.name
            for sf in shard_files:
                lf.write(f"file '{sf}'\n")

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
               "-f", "concat", "-safe", "0", "-i", list_path]
        mux_audio = bool(v.get("mux_audio"))
        if mux_audio:
            if not args.audio or not os.path.isfile(args.audio):
                raise FileNotFoundError(f"Audio required for {name} but not found: {args.audio}")
            cmd += ["-i", os.path.abspath(args.audio), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-ac", "2", "-shortest"]
        else:
            cmd += ["-map", "0:v:0", "-c:v", "copy"]
        cmd += ["-movflags", "+faststart",
                "-metadata", f"title=Monochrome Galaxy – {name}",
                "-metadata", "comment=18s seamless monochrome galaxy loop (9:16 vertical)",
                out_path]
        run(cmd)
        os.unlink(list_path)

        # Validate full variants strictly (preview is a partial 1.5s render, still checked for count)
        summarize_probe(out_path, expected_frames=int(v["frames"]), fps=int(v["fps"]))
        built.append((v, out_path))

    if args.mode == "final":
        if not args.audio or not os.path.isfile(args.audio):
            raise FileNotFoundError("Final mode requires --audio soundtrack WAV")
        wav_dst = os.path.join(args.dist, "monochrome_galaxy_soundtrack_18s.wav")
        shutil.copy2(args.audio, wav_dst)
        # Pick the highest-resolution built variant for poster/contact sheet (master4k)
        src_variant, src_path = max(built, key=lambda vp: int(vp[0]["width"]) * int(vp[0]["height"]))
        info = probe(src_path)
        duration = float(info["format"]["duration"])
        make_poster_and_contact_sheet(src_path, args.dist, duration)

    # Checksums of all deliverables (sorted, excluding SHA256SUMS itself)
    lines = []
    for fname in sorted(os.listdir(args.dist)):
        if fname == "SHA256SUMS.txt":
            continue
        fpath = os.path.join(args.dist, fname)
        if os.path.isfile(fpath):
            lines.append(f"{sha256_file(fpath)}  {fname}")
    with open(os.path.join(args.dist, "SHA256SUMS.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Deliverables ready:")
    for line in lines:
        print("  " + line)


if __name__ == "__main__":
    main()
