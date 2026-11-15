# Knitout export

Generate `.k` machine instructions from stitch images. See the
[main README](../README.md) for installation. All commands below run from the
repository root.

## Examples

Export one pattern to an explicit file:

```bash
python3 knitout/knitout.py patterns/basic/jersey.png jersey.k --flip-vertical
```

Combine a folder of patterns into one file:

```bash
python3 knitout/knitout.py --folder patterns/pleats/angles/ combined.k --flip-vertical
```

Accepts one or more image paths; `--folder` recursively includes supported images
in folders. The final positional argument can be an output `.k` file or a folder.
A single output file combines inputs with separator drop passes. An output folder
receives separate files. Without an output argument, files go under
`out/<input-name>/<YYYY-MM-DD>/knitout/`.

Images are converted to grayscale: values below 15 are Knit, 15–219 are Interlock,
and 220–255 are Purl. Canonical values are black (`0`), gray (`136`), and white
(`238`). Supported formats: PNG, JPEG, BMP, and TIFF.

## Options

| Flag                                      | Effect                                                                     |
| ----------------------------------------- | -------------------------------------------------------------------------- |
| `--flip-vertical`                         | Flip the pattern and shape mask so knitting starts at the image bottom     |
| `--shape-path PATH`                       | Apply a matching shape mask; alias: `--shape-mask`                         |
| `--shape-margin N`                        | Transfer neighboring edge stitches during shaping; 0–4, default 2          |
| `--tile-to-width N`, `--tile-to-height N` | Repeat the image toward the requested size using whole tiles; never shrink |
| `--testing-mode`                          | Alternate carriers `7` and `8`; alias: `--knitout-testing-mode`            |
| `--color-passes N`                        | Pattern passes per carrier in testing mode; default 2                      |
| `--single-bed-interlock`                  | Knit plain rows as two single-bed interlock parity passes                  |
| `--skip-bind-off`                         | Drop active stitches instead of binding off                                |

Use `--help` for the full command syntax.

## Shaping

An opaque mask includes pixels with grayscale values below 250. If any pixel has
transparency, alpha instead determines inclusion: nonzero alpha is active.
The mask must match the pattern dimensions, or the source dimensions before tiling.

Each active row must contain one continuous run of stitches. Consecutive active
rows must overlap, with edge changes of at most two stitches per side. Empty
shapes, holes, islands, and gaps between active rows are rejected. With a mask,
each edge keeps at least `shape-margin + 1` front-knit stitches, clamped to the
active width; these borders override the pattern’s stitch choices.

The generator also rejects unsafe transfers, missing split donors, and excessive
loop stacking. Errors identify the row and edge when applicable; row indices are
zero-based after any vertical flip. Split increases require machine/backend
support for split stitches.

## Designer integration

**File → Export Knitout…** uses the committed Pattern and Shaping layers and flips
both vertically. A fully included Shaping layer uses unshaped output.
**File → Knitout carriers** selects single-carrier output or the two-carrier testing
mode. Color is only for previews. Invalid shaping shows the generator’s message
in a warning popup and leaves the destination file unchanged.

`generator.py` contains shared knitting and shaping logic;
`generator_alt_carriers.py` adds carrier scheduling; `language.py` tracks held
loops for shaping validation.
