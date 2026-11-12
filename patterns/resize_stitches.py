#!/usr/bin/env python3

# Resize pattern images so each source pixel renders as a stitch

from __future__ import annotations

import argparse
from fractions import Fraction
import math
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".bmp", ".gif", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def parse_stitch_ratio(value: str) -> tuple[int, int]:
    text = value.strip().lower()
    for separator in (",", ":", "/"):
        text = text.replace(separator, "x")

    parts = [part for part in text.split("x") if part]
    if len(parts) == 1:
        try:
            scale = int(parts[0])
        except ValueError:
            try:
                ratio = Fraction(parts[0]).limit_denominator(20)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    "stitch ratio must be a positive number or WIDTHxHEIGHT"
                ) from exc
            if ratio <= 0:
                raise argparse.ArgumentTypeError("stitch ratio must be positive")
            return ratio.numerator, ratio.denominator
        if scale <= 0:
            raise argparse.ArgumentTypeError("stitch ratio values must be positive")
        return scale, scale
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "stitch ratio must look like 11x10, 11,10, 11:10, 1.1, or 11"
        )

    try:
        width_scale, height_scale = (int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("stitch ratio values must be integers") from exc

    if width_scale <= 0 or height_scale <= 0:
        raise argparse.ArgumentTypeError("stitch ratio values must be positive")
    return width_scale, height_scale


def iter_image_paths(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    glob = path.rglob if recursive else path.glob
    return sorted(
        image_path
        for image_path in glob("*")
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
    )


def output_path_for(
    input_path: Path,
    input_root: Path,
    output: Path | None,
    suffix: str,
) -> Path:
    if output is None:
        return input_path.with_name(f"{input_path.stem}{suffix}{input_path.suffix}")

    if output.suffix:
        return output

    relative_path = (
        input_path.relative_to(input_root) if input_root.is_dir() else Path(input_path.name)
    )
    return output / relative_path.with_name(f"{relative_path.stem}{suffix}{relative_path.suffix}")


def resize_pattern(
    input_path: Path,
    output_path: Path,
    stitch_ratio: tuple[int, int],
    min_width: int,
    overwrite: bool,
) -> tuple[int, int, int, int]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")

    with Image.open(input_path) as image:
        source = image.copy()

    width_scale, height_scale = stitch_ratio
    stitch_width = source.width * width_scale
    stitch_height = source.height * height_scale
    resized = source.resize((stitch_width, stitch_height), Image.Resampling.NEAREST)

    if resized.width < min_width:
        min_scale = math.ceil(min_width / resized.width)
        resized = resized.resize(
            (resized.width * min_scale, resized.height * min_scale),
            Image.Resampling.NEAREST,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    resized.save(output_path)
    return source.width, source.height, resized.width, resized.height


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Expand pattern images with nearest-neighbor scaling so each source "
            "pixel has the requested stitch ratio."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Pattern image or directory of pattern images to resize.",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        help=(
            "Output image path or output directory. If omitted, writes next to each "
            "input using the output suffix."
        ),
    )
    parser.add_argument(
        "--stitch-ratio",
        type=parse_stitch_ratio,
        default=parse_stitch_ratio("11x10"),
        metavar="WIDTHxHEIGHT",
        help=(
            "Pixel expansion for one stitch, such as 11x10, 11:10, 1.1, or 11. "
            "Default: 11x10."
        ),
    )
    parser.add_argument(
        "--min-width",
        type=int,
        default=500,
        help="Minimum output width in pixels. Default: 500.",
    )
    parser.add_argument(
        "--suffix",
        default="-resized",
        help="Suffix used when writing outputs beside inputs or into an output directory. Default: -resized.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When input is a directory, process image files in nested directories too.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow existing output files to be replaced.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.min_width <= 0:
        parser.error("--min-width must be positive")
    if not args.suffix and (args.output is None or not args.output.suffix):
        parser.error("--suffix cannot be empty unless writing one input to one output file")

    input_path = args.input
    image_paths = iter_image_paths(input_path, args.recursive)
    if not image_paths:
        parser.error(f"No image files found in {input_path}")

    if len(image_paths) > 1 and args.output is not None and args.output.suffix:
        parser.error("An output file path can only be used with a single input image")

    for image_path in image_paths:
        to_path = output_path_for(image_path, input_path, args.output, args.suffix)
        source_width, source_height, output_width, output_height = resize_pattern(
            image_path,
            to_path,
            args.stitch_ratio,
            args.min_width,
            args.overwrite,
        )
        print(
            f"{image_path} ({source_width}x{source_height}) -> "
            f"{to_path} ({output_width}x{output_height})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
