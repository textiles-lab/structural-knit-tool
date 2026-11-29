# Structural Knit Tool

Design structural knits and preview their 3D behavior,
with Knitout export for fabrication.

This repository contains code for **Design, Fabrication, and Simulation of
Structural Knits**, by Angelica M. Bonilla Fominaya, Aren E. Davey, Andrew
Spielberg, and James McCann, for the ACM Symposium on Computational
Fabrication (SCF ’26), 2026. [doi:10.1145/3828611.3845648](https://doi.org/10.1145/3828611.3845648).

## Setup

Use Python 3.10 or newer. From the repository root, create a virtual environment
and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

If you are running Jax on CUDA for GPU performance, make sure your Jax and Jaxlib installations are for the version of CUDA Installed in your computer.
## Run

Start the designer with a blank 50 × 50 stitch grid:

```bash
python3 designer.py
```

Or with a custom grid layout OR a JSON or PNG file as an initial pattern:

```bash
python3 designer.py --width 80 --height 60 --stitch-ratio 0.8
python3 designer.py --pattern patterns/upenn/knit_3d_peaks.png
```

To preview a pattern directly in the simulator:

```bash
python3 simulator/main.py patterns/origami/herringbone.png --config simulator/data/config.json
```

Run these commands from the repository root with the virtual environment active.
The simulator’s config path is relative to the working directory, so pass
`--config` as shown when launching from the root.

## Workflow

1. Draw stitches or mountain/valley crease lines in the **Pattern** layer.
2. Use **Shaping** to include or exclude stitches; use **Color** for preview colors.
3. Choose **Simulate → Run simulation** to preview the committed design.
4. Save editable work as JSON, export layer PNGs, or choose **File → Export Knitout…**
   to generate a `.k` file. Unsupported shaping shows the generator’s error message.

| Location                 | Contents                                          |
| ------------------------ | ------------------------------------------------- |
| [designer/](designer/)   | Editor controls, file formats, and code overview  |
| [knitout/](knitout/)     | Knitout CLI examples, options, and shaping limits |
| [simulator/](simulator/) | JAX solver and PyVista/Qt viewer                  |
| [patterns/](patterns/)   | Example stitch images                             |

## Citation

Angelica M. Bonilla Fominaya, Aren E. Davey, Andrew Spielberg, and James McCann. 2026. _Design, Fabrication, and Simulation of Structural Knits_. Proceedings of
the 11th ACM Symposium on Computational Fabrication (SCF ’26).
[doi:10.1145/3828611.3845648](https://doi.org/10.1145/3828611.3845648).
