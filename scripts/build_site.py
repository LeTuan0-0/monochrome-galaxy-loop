#!/usr/bin/env python3
"""
Build the hosted / chat-embeddable showcase from showcase/index.html.

  pages: docs/index.html — local preview images (small), release URLs for
         videos, soundtrack, 4K poster, contact sheet and checksums.
  chat : self-contained HTML for embedding in chat — absolute URLs for every
         asset (Pages for light preview images, release for media/downloads).
"""
import argparse
import os
import shutil

REPO = "LeTuan0-0/monochrome-galaxy-loop"
TAG = "showcase-v3"
REL = f"https://github.com/{REPO}/releases/download/{TAG}"
PAGES = f"https://letuan0-0.github.io/{REPO.split('/')[1]}"

MEDIA = [
    "monochrome_galaxy_4k60_hevc10.mp4",
    "monochrome_galaxy_1080p60_h264.mp4",
    "monochrome_galaxy_soundtrack_18s.wav",
    "poster.png",
    "contact_sheet.png",
    "SHA256SUMS.txt",
]
PREVIEW_IMAGES = ["poster_preview.jpg", "layers_overlay.png", "contact_sheet.png"]


def build_html(src: str, mode: str) -> str:
    s = open(src, encoding="utf-8").read()
    # 1) Media downloads + checksums -> release asset URLs
    for name in MEDIA:
        s = s.replace(f'href="{name}"', f'href="{REL}/{name}"')
    # 2) Video sources: initial <video src> attribute + JS quality switcher
    for name in ("monochrome_galaxy_1080p60_h264.mp4", "monochrome_galaxy_4k60_hevc10.mp4"):
        s = s.replace(f'src="{name}"', f'src="{REL}/{name}"')
        s = s.replace(f"src: '{name}'", f"src: '{REL}/{name}'")
    # 3) Light preview images
    if mode == "pages":
        img_base = ""
        og = f"{PAGES}/poster_preview.jpg"
    else:
        img_base = PAGES + "/"
        og = f"{PAGES}/poster_preview.jpg"
    for name in ("poster_preview.jpg", "layers_overlay.png"):
        s = s.replace(f'poster="{name}"', f'poster="{img_base}{name}"')
        s = s.replace(f'src="{name}"', f'src="{img_base}{name}"')
    # contact_sheet.png appears both as download href (already rewritten) and <img src>
    s = s.replace('src="contact_sheet.png"', f'src="{img_base}contact_sheet.png"')
    s = s.replace('content="poster_preview.jpg"', f'content="{og}"')
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="showcase/index.html")
    ap.add_argument("--mode", choices=["pages", "chat"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy-assets", action="store_true", help="copy light preview assets next to the output")
    args = ap.parse_args()

    html = build_html(args.src, args.mode)
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    if args.copy_assets:
        showcase = os.path.dirname(args.src)
        for name in PREVIEW_IMAGES:
            shutil.copy2(os.path.join(showcase, name), os.path.join(out_dir, name))
    print(f"Wrote {args.out} ({len(html)} bytes, mode={args.mode})")


if __name__ == "__main__":
    main()
