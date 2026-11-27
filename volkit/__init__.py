"""Light-Sheet & Volume Imaging Toolkit: 3-D microscopy analysis for light-sheet and confocal stacks: deskewing,
stripe removal, resampling, stitching, multiview fusion, 3-D deconvolution, segmentation and tracking.

Subpackages and modules:
- registry.py  Param, Tool, register(), get(), all_tools(): the tool registry everything else reads
- results.py   Result (metrics, images, tables, plots, notes; save to a folder)
- render.py    arrays -> PNG data URLs (colour maps, label colours, composites)
- io.py        input loaders by kind (image, stack, volume, table, text)
- synth.py     synthetic data with ground truth for demos and tests
- tools/       one module per group of tools; importing it registers them
- cli.py       `python -m volkit list | help TOOL | run TOOL [FILE]`
- web/         FastAPI app + static front end (`python run_web.py`)
"""
__version__ = "0.1.0"
