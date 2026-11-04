import numpy as np


def _ensure_project_import_path():
    import os
    import sys

    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)


if __package__ in (None, ""):
    _ensure_project_import_path()
    from knitout.generator import (
        DEFAULT_SHAPE_MARGIN,
        MAX_SHAPE_MARGIN,
        KnitoutGenerator,
        load_shape_mask_for_knitout,
    )
    from knitout.generator_alt_carriers import (
        TESTING_ALTERNATE_CARRIERS,
        TESTING_CARRIER_PASS_INTERVAL,
        TESTING_SETUP_ROWS_PER_CARRIER,
        KnitoutGeneratorTesting,
    )
    from knitout.language import KnittingStateTracker, KnitoutWriter
    from knitout.patterns import (
        TAG_SIZE,
        KnitoutPattern,
        get_tag_size,
        validate_pixel_data,
    )
else:
    from .generator import (
        DEFAULT_SHAPE_MARGIN,
        MAX_SHAPE_MARGIN,
        KnitoutGenerator,
        load_shape_mask_for_knitout,
    )
    from .generator_alt_carriers import (
        TESTING_ALTERNATE_CARRIERS,
        TESTING_CARRIER_PASS_INTERVAL,
        TESTING_SETUP_ROWS_PER_CARRIER,
        KnitoutGeneratorTesting,
    )
    from .language import KnittingStateTracker, KnitoutWriter
    from .patterns import TAG_SIZE, KnitoutPattern, get_tag_size, validate_pixel_data


def generate_knitout(
    pixel_data,
    flip_vertical=False,
    testing_mode=False,
    shape_mask=None,
    shape_path=None,
    shape_margin=DEFAULT_SHAPE_MARGIN,
    **kwargs,
):
    rows = validate_pixel_data(pixel_data)
    active_shape_mask = shape_mask
    if active_shape_mask is None and shape_path:
        active_shape_mask = load_shape_mask_for_knitout(shape_path)
    if active_shape_mask is not None:
        active_shape_mask = np.asarray(active_shape_mask, dtype=bool)
        if flip_vertical:
            active_shape_mask = np.flipud(active_shape_mask)
    if flip_vertical:
        rows = list(reversed(rows))
    generator_class = KnitoutGeneratorTesting if testing_mode else KnitoutGenerator
    return generator_class(
        shape_mask=active_shape_mask,
        shape_margin=shape_margin,
        **kwargs,
    ).run_program(rows)


SUPPORTED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SINGLE_FILE_SEPARATOR_DROP_PASSES = 2


def default_output_dir(input_path, leaf_name):
    from datetime import datetime
    from pathlib import Path

    path = Path(input_path)
    input_name = path.stem if path.is_file() else path.name
    project_root = Path(__file__).resolve().parents[1]
    date_text = datetime.now().strftime("%Y-%m-%d")
    output_dir = project_root / "out" / input_name / date_text / leaf_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def discover_pattern_images(input_path, allow_folders=False):
    from pathlib import Path

    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported pattern image type: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Pattern input not found: {path}")
    if not allow_folders:
        raise ValueError(f"Folder input requires --folder: {path}")

    def sort_key(image_path):
        try:
            relative_path = image_path.relative_to(path)
        except ValueError:
            relative_path = image_path
        return relative_path.as_posix().lower()

    return sorted(
        (
            child
            for child in path.rglob("*")
            if child.is_file() and child.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=sort_key,
    )


def pattern_output_relative_path(input_path, pattern_path):
    from pathlib import Path

    input_path = Path(input_path)
    pattern_path = Path(pattern_path)
    if input_path.is_dir():
        try:
            return pattern_path.relative_to(input_path).with_suffix(".k")
        except ValueError:
            pass
    return Path(f"{pattern_path.stem}.k")


def output_file_for_pattern(input_path, pattern_path, output_arg=None):
    from pathlib import Path

    if output_arg:
        output_dir = Path(output_arg)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = default_output_dir(input_path, "knitout")

    output_path = output_dir / pattern_output_relative_path(input_path, pattern_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def looks_like_output_path(path_arg):
    from pathlib import Path

    path = Path(path_arg)
    if path.exists() and path.is_dir():
        return False
    return path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES


def split_pattern_inputs_and_output(path_args):
    if len(path_args) > 1 and looks_like_output_path(path_args[-1]):
        return path_args[:-1], path_args[-1]
    return path_args, None


def split_knitout_header(text):
    lines = text.splitlines()
    if not lines:
        return [], []

    header = []
    index = 0
    if lines[index].startswith(";!knitout-"):
        header.append(lines[index])
        index += 1
    while index < len(lines) and lines[index].startswith(";;"):
        header.append(lines[index])
        index += 1
    return header, lines[index:]


def needle_sort_key(needle):
    bed = needle[0]
    number = int(needle[1:])
    bed_order = 0 if bed == "f" else 1
    return bed_order, number


def collect_referenced_needles(knitout_text):
    import re

    needles = set()
    for line in knitout_text.splitlines():
        if line.startswith(";"):
            continue
        needles.update(
            re.findall(r"(?<![A-Za-z0-9_])([fb]-?\d+)(?![A-Za-z0-9_])", line)
        )
    return sorted(needles, key=needle_sort_key)


def separator_drop_lines(
    source_name, needles, drop_passes=SINGLE_FILE_SEPARATOR_DROP_PASSES
):
    lines = [f";separator drops after {source_name}"]
    if not needles:
        lines.append(";separator drops skipped; no needles found")
        return lines

    sorted_needles = sorted(needles, key=needle_sort_key)
    for pass_index in range(drop_passes):
        ordered_needles = (
            sorted_needles if pass_index % 2 == 0 else list(reversed(sorted_needles))
        )
        lines.append(f";separator drop pass {pass_index + 1}")
        for needle in ordered_needles:
            lines.append(f"drop {needle}")
    return lines


def combine_knitout_files(generated_patterns):
    if not generated_patterns:
        raise ValueError("No generated patterns to combine.")

    first_path, first_text = generated_patterns[0]
    header, body = split_knitout_header(first_text)
    combined_lines = list(header)
    combined_lines.append(f";pattern start {first_path.name}")
    combined_lines.extend(body)

    previous_path = first_path
    previous_needles = collect_referenced_needles(first_text)
    for path, text in generated_patterns[1:]:
        combined_lines.extend(
            separator_drop_lines(previous_path.name, previous_needles)
        )
        _header, body = split_knitout_header(text)
        combined_lines.append(f";pattern start {path.name}")
        combined_lines.extend(body)
        previous_path = path
        previous_needles = collect_referenced_needles(text)

    return "\n".join(combined_lines) + "\n"


def generator_kwargs_from_args(args):
    kwargs = {
        "skip_bind_off": args.skip_bind_off,
        "single_bed_interlock": args.single_bed_interlock,
        "shape_margin": args.shape_margin,
    }
    if args.testing_mode:
        kwargs["carrier_pass_interval"] = args.color_passes
    return kwargs


def generate_knitout_for_image(image_path, load_pattern_image, args):
    pattern_image = load_pattern_image(image_path)
    source_shape = np.shape(pattern_image)

    pattern_image_height = np.shape(pattern_image)[0]
    pattern_image_width = np.shape(pattern_image)[1]
    repeat_height = 1
    repeat_width = 1

    # depending on the parameters and the pattern dimensions, change the repeat scale.
    if args.tile_to_width != None and args.tile_to_width > pattern_image_width:
        repeat_width = args.tile_to_width // pattern_image_width
    if args.tile_to_height != None and args.tile_to_height > pattern_image_height:
        repeat_height = args.tile_to_height // pattern_image_height

    if repeat_width != 1 or repeat_height != 1:
        print(f"Tiling by {repeat_width}x{repeat_height}")
        pattern_image = np.tile(pattern_image, [repeat_height, repeat_width])

    shape_mask = None
    if args.shape_path:
        shape_mask = np.asarray(
            load_shape_mask_for_knitout(args.shape_path), dtype=bool
        )
        if shape_mask.shape == source_shape:
            shape_mask = np.tile(shape_mask, [repeat_height, repeat_width])
        elif shape_mask.shape != np.shape(pattern_image):
            raise ValueError(
                "Pattern and shape mask dimensions must match after tiling; "
                f"pattern is {np.shape(pattern_image)[1]} x {np.shape(pattern_image)[0]}, "
                f"shape is {shape_mask.shape[1]} x {shape_mask.shape[0]}."
            )

    return generate_knitout(
        pattern_image,
        flip_vertical=args.flip_vertical,
        testing_mode=args.testing_mode,
        shape_mask=shape_mask,
        **generator_kwargs_from_args(args),
    )


__all__ = [
    "KnitoutGenerator",
    "KnitoutGeneratorTesting",
    "KnitoutPattern",
    "KnitoutWriter",
    "KnittingStateTracker",
    "DEFAULT_SHAPE_MARGIN",
    "MAX_SHAPE_MARGIN",
    "TAG_SIZE",
    "TESTING_ALTERNATE_CARRIERS",
    "TESTING_CARRIER_PASS_INTERVAL",
    "TESTING_SETUP_ROWS_PER_CARRIER",
    "combine_knitout_files",
    "discover_pattern_images",
    "generate_knitout",
    "get_tag_size",
    "main",
    "validate_pixel_data",
]


def main(argv=None):
    import argparse
    from pathlib import Path

    _ensure_project_import_path()
    from simulator.mesh.pattern_io import load_pattern_image

    parser = argparse.ArgumentParser(
        description=(
            "Generate knitout from pattern image files, "
            "or folders when --folder is set."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        metavar="pattern_input",
        help=(
            "Pattern image file(s). Folder inputs require --folder. "
            "If the final path is not an image, "
            "it is treated as an optional output .k file or output folder."
        ),
    )
    parser.add_argument(
        "--folder",
        action="store_true",
        help="Allow positional inputs to be folders and expand supported pattern images inside them.",
    )
    parser.add_argument(
        "--tile-to-width",
        type=int,
        help="Tile the pattern so that it becomes close to given width.",
    )
    parser.add_argument(
        "--tile-to-height",
        type=int,
        help="Tile the pattern so that it becomes close to given height.",
    )
    parser.add_argument(
        "--flip-vertical",
        action="store_true",
        help="Flip the pattern vertically before generating knitout.",
    )
    parser.add_argument(
        "--skip-bind-off",
        action="store_true",
        help="Drop all active stitches at the end instead of knitting the bind off.",
    )
    parser.add_argument(
        "--testing-mode",
        "--knitout-testing-mode",
        dest="testing_mode",
        action="store_true",
        help="Generate knitout with KnitoutGeneratorTesting carrier alternation.",
    )
    parser.add_argument(
        "--single-bed-interlock",
        action="store_true",
        help="Knit plain rows as two single-bed interlock parity passes.",
    )
    parser.add_argument(
        "--shape-path",
        "--shape-mask",
        dest="shape_path",
        type=str,
        help="Path to a shape image file to use for shaping the pattern.",
    )
    parser.add_argument(
        "--shape-margin",
        type=int,
        default=DEFAULT_SHAPE_MARGIN,
        help=(
            "Number of active neighbor stitches to transfer with each increase or decrease; "
            "shape masks keep at least margin + 1 front-knit stitches at both edges "
            f"(0-{MAX_SHAPE_MARGIN}, default: {DEFAULT_SHAPE_MARGIN})."
        ),
    )
    parser.add_argument(
        "--color-passes",
        type=int,
        default=TESTING_CARRIER_PASS_INTERVAL,
        help=(
            "Number of pattern passes per color carrier in testing mode "
            f"(default: {TESTING_CARRIER_PASS_INTERVAL})."
        ),
    )
    args = parser.parse_args(argv)

    if args.color_passes < 1:
        parser.error("--color-passes must be at least 1.")
    if args.color_passes != TESTING_CARRIER_PASS_INTERVAL and not args.testing_mode:
        parser.error("--color-passes requires --testing-mode.")
    if args.shape_margin < 0 or args.shape_margin > MAX_SHAPE_MARGIN:
        parser.error(f"--shape-margin must be between 0 and {MAX_SHAPE_MARGIN}.")

    pattern_inputs, output_arg = split_pattern_inputs_and_output(args.paths)
    input_pattern_paths = []
    try:
        for pattern_input in pattern_inputs:
            input_path = Path(pattern_input)
            for image_path in discover_pattern_images(
                input_path,
                allow_folders=args.folder,
            ):
                input_pattern_paths.append((input_path, image_path))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if not input_pattern_paths:
        parser.error(
            "No supported pattern images found in: "
            + ", ".join(str(path) for path in pattern_inputs)
        )

    if output_arg and Path(output_arg).suffix:
        try:
            generated_patterns = [
                (
                    image_path,
                    generate_knitout_for_image(image_path, load_pattern_image, args),
                )
                for _input_path, image_path in input_pattern_paths
            ]
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        combined_knitout = combine_knitout_files(generated_patterns)
        output_path = Path(output_arg)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(combined_knitout, encoding="utf-8")
        print(f"Wrote {output_path}")
        return

    for input_path, image_path in input_pattern_paths:
        try:
            knitout_text = generate_knitout_for_image(
                image_path, load_pattern_image, args
            )
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        output_path = output_file_for_pattern(input_path, image_path, output_arg)
        output_path.write_text(knitout_text, encoding="utf-8")
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
