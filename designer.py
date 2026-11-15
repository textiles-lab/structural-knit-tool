# This launches design tool:
import argparse
import sys


def grid_size(value):
    from designer.constants import MAX_DIMENSION

    value = int(value)
    if not 1 <= value <= MAX_DIMENSION:
        raise argparse.ArgumentTypeError(
            f"grid dimensions must be between 1 and {MAX_DIMENSION}"
        )
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        help="Open a design JSON or pattern PNG (overrides grid dimensions)",
    )
    parser.add_argument(
        "--width", type=grid_size, default=50, help="Columns (default: 50)"
    )
    parser.add_argument(
        "--height", type=grid_size, default=50, help="Rows (default: 50)"
    )
    parser.add_argument(
        "--stitch-ratio",
        type=float,
        default=1.0,
        help="Stitch width / height (default: 1.0)",
    )
    args = parser.parse_args(argv)

    from qtpy import QtWidgets
    from designer.window import DesignerWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    try:
        window = DesignerWindow(
            args.width,
            args.height,
            stitch_ratio=args.stitch_ratio,
            pattern_path=args.pattern,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    window.show()
    return app.exec_() if hasattr(app, "exec_") else app.exec()


if __name__ == "__main__":
    sys.exit(main())
