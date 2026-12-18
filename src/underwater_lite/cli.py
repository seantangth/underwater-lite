"""Command line: underwater-lite INPUT OUTPUT_DIR"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image

from . import __version__
from .model import CLASSES, FIT_MODES, UnderwaterLite

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _collect(inp: Path, recursive: bool):
    if inp.is_file():
        return [inp]
    if inp.is_dir():
        files = inp.rglob("*") if recursive else inp.iterdir()
        return sorted(p for p in files if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    raise SystemExit(f"underwater-lite: {inp} does not exist")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="underwater-lite",
        description="Restore underwater photos and segment coral, fish, elasmobranchs and other objects "
                    f"(classes: {', '.join(CLASSES)}).")
    p.add_argument("input", type=Path, help="an image file or a folder of images")
    p.add_argument("output", type=Path, help="folder for the results (created if missing)")
    p.add_argument("--fit", choices=FIT_MODES, default="stretch",
                   help="stretch: resize to the model's 1024x768 input (default, as in the challenge); "
                        "pad: keep the aspect ratio and mirror-pad")
    p.add_argument("--sharpen", type=float, default=1.0,
                   help="scale of the model's detail boost: 1 = as trained (default), 0 = off")
    p.add_argument("--class-bias", default=None, metavar="SPEC",
                   help="logit offsets per class, e.g. 'fish=0.5,elasmobranch=1.5', or 'leaderboard' for the offsets "
                        "the challenge submission used (default: none)")
    p.add_argument("--overlay", action="store_true", help="also save the restored image with the mask tinted on it")
    p.add_argument("--no-restored", action="store_true", help="do not save the restored image")
    p.add_argument("--no-mask", action="store_true", help="do not save the mask")
    p.add_argument("--recursive", action="store_true", help="look for images in sub-folders too")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for ONNX Runtime")
    p.add_argument("--model", type=Path, default=None, help="use another underwater-lite ONNX file")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    files = _collect(args.input, args.recursive)
    if not files:
        print(f"underwater-lite: no images found in {args.input}", file=sys.stderr)
        return 1
    model = UnderwaterLite(model_path=args.model, threads=args.threads, fit=args.fit, sharpen=args.sharpen,
                           class_bias=args.class_bias)
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.input if args.input.is_dir() else args.input.parent
    failed = 0
    for f in files:
        rel = f.relative_to(root).with_suffix("")
        dest = args.output / rel.parent
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            res = model(f)
        except Exception as e:  # keep going through a folder; report bad files
            failed += 1
            print(f"{f}: skipped ({e})", file=sys.stderr)
            continue
        if not args.no_restored:
            Image.fromarray(res.restored).save(dest / f"{rel.name}_restored.png")
        if not args.no_mask:
            res.mask_image().save(dest / f"{rel.name}_mask.png")
        if args.overlay:
            Image.fromarray(res.overlay()).save(dest / f"{rel.name}_overlay.jpg", quality=92)
        shares = ", ".join(f"{c} {v:.0%}" for c, v in res.class_fractions().items() if c != "background" and v >= 0.005)
        print(f"{f}: {time.perf_counter() - t0:.2f}s" + (f" ({shares})" if shares else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
