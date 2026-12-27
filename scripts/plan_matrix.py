#!/usr/bin/env python3
"""Build the GitHub Actions shard matrix + variant manifest for a render mode."""
import json
import sys


def build_plan(mode: str) -> dict:
    if mode == "preview":
        variants = [
            {
                "name": "preview",
                "out": "preview_1080p60.mp4",
                "total": 1080,       # full 18s loop timeline (u = frame / 1080)
                "frames": 90,        # render only the first 1.5 s for a fast smoke test
                "width": 1080,
                "height": 1920,
                "fps": 60,
                "codec": "h264",
                "bit_depth": 8,
                "crf": 22,
                "preset": "veryfast",
                "shards": 1,
                "mux_audio": False,
                "final": False,
            }
        ]
    elif mode == "final":
        variants = [
            {
                "name": "master4k",
                "out": "monochrome_galaxy_4k60_hevc10.mp4",
                "total": 1080,
                "frames": 1080,
                "width": 2160,
                "height": 3840,
                "fps": 60,
                "codec": "hevc",
                "bit_depth": 10,
                "crf": 16,
                "preset": "medium",
                "shards": 6,
                "mux_audio": True,
                "final": True,
            },
            {
                "name": "universal",
                "out": "monochrome_galaxy_1080p60_h264.mp4",
                "total": 1080,
                "frames": 1080,
                "width": 1080,
                "height": 1920,
                "fps": 60,
                "codec": "h264",
                "bit_depth": 8,
                "crf": 15,
                "preset": "slow",
                "shards": 3,
                "mux_audio": True,
                "final": True,
            },
        ]
    else:
        raise SystemExit(f"Unknown mode: {mode} (expected preview or final)")

    matrix = []
    for v in variants:
        shards = int(v["shards"])
        frames_total = int(v["frames"])
        for i in range(shards):
            start = (i * frames_total) // shards
            end = ((i + 1) * frames_total) // shards
            matrix.append(
                {
                    "variant": v["name"],
                    "shard_index": i,
                    "shards": shards,
                    "start": start,
                    "end": end,
                    "total": v["total"],
                    "width": v["width"],
                    "height": v["height"],
                    "fps": v["fps"],
                    "codec": v["codec"],
                    "bit_depth": v["bit_depth"],
                    "crf": v["crf"],
                    "preset": v["preset"],
                    "artifact": f"shard-{v['name']}-{i:02d}",
                }
            )
    return {"matrix": {"include": matrix}, "variants": variants}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "preview"
    print(json.dumps(build_plan(mode)))
