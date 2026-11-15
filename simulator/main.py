import argparse

# Support launching inside this folder with `python -m main` or `python main.py`.
if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "simulator"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", help="Grayscale knit/interlock/purl stitch image")
    parser.add_argument(
        "--shape", help="Optional shape mask matching the input dimensions"
    )
    parser.add_argument(
        "--pattern", help="Optional RGB colorwork matching the input dimensions"
    )
    parser.add_argument(
        "--config",
        default="data/config.json",
        help="JSON settings file, relative to the working directory (default: data/config.json)",
    )
    args = parser.parse_args(argv)

    from .visualizer import run

    return run(args.input, args.shape, args.pattern, args.config)


if __name__ == "__main__":
    main()
