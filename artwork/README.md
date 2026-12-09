# LaTeX figures

These are the drawing sources for Figures 1, 2, 5, and 6, extracted from the
December 9, 2026 manuscript. They retain the original drawing commands, IBM
palette, 5.125-inch working width, and 10-point body type. Captions are in the
paper rather than in these standalone drawings.

```sh
python artwork/build.py
```

This requires a TeX distribution providing `pdflatex`, the `standalone` class,
TikZ, `amsmath`, `bm`, and `colortbl`. Output goes to `artwork/output/`.
The figure-number mapping and source hashes are recorded in `provenance.json`.
Figure 2 prints the rounded, shaded matrix; the unrounded transition matrix
can be regenerated with the Ising model code using lattice size 2, inverse
temperature 0.45, and field 0.25. At lattice size 2 each site has two distinct
neighbors; the size-4 experiment has four.
