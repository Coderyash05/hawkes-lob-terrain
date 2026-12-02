"""Assemble recorded PNG frames into a looping GIF.

    python viz/tools/make_gif.py <frames dir> docs/viz.gif [--width 720] [--fps 5 --step 2] [--colors 64]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--colors", type=int, default=128)
    ap.add_argument("--step", type=int, default=1, help="keep every n-th frame (fps is the output rate)")
    args = ap.parse_args()

    paths = sorted(args.frames.glob("f*.png"))[:: args.step]
    rgb = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        h = round(im.height * args.width / im.width)
        rgb.append(im.resize((args.width, h), Image.LANCZOS))
    # one global palette (from a mosaic of sampled frames) so unchanged pixels stay identical
    # between frames and the GIF encoder can skip them
    sample = rgb[:: max(1, len(rgb) // 12)]
    mosaic = Image.new("RGB", (args.width, sample[0].height * len(sample)))
    for k, im in enumerate(sample):
        mosaic.paste(im, (0, k * im.height))
    pal = mosaic.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in rgb]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 / args.fps),
                   loop=0, optimize=True, disposal=1)
    print(f"{len(frames)} frames -> {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
