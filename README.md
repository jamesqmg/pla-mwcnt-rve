# pla-mwcnt-rve

Code and results for *Fast Fourier Transform (FFT)-Based Homogenisation of Idealised Wavy-Nanotube Cells for
Polylactic Acid/Multi-Walled Carbon Nanotube (PLA/MWCNT) Composite Axial Stiffness* (ICMEM 2027). Release
`icmem2027-v1.0` is the version the paper cites.

Periodic cells of aligned, sinusoidal, solid nanotubes in PLA are voxelised and homogenised with an
FFT (Moulinec–Suquet) solver. The repository holds the solver, the scripts that ran every solve
reported in the paper, the result files those solves wrote, and the scripts that draw the figures
from those result files.

## Layout

| Path | What it is |
|---|---|
| `src/uq/rve_fft.py` | The FFT homogenisation solver of record: voxelisation of straight and wavy tubes, the Lippmann–Schwinger fixed-point solve, the full stiffness tensor, von Mises fields. |
| `src/uq/rve_*.py`, `micromechanics.py`, `mori_tanaka.py` | Geometry generators, the voxel finite-element comparison solver, and the closed forms used for verification. |
| `src/fe_rve/spike_*.py` | The production runs. Each writes one file in `results/`. |
| `src/fe_rve/paper_fig*.py`, `generate_fig_*.py` | Figure scripts. They read `results/` only and never solve. |
| `results/rve_*.json` | Every number in the paper, as written by the runs. |
| `docs/slab-analysis-plan.md` | The analysis of the cell-size study, fixed before those runs. |
| `docs/results-icmem2.md` | Every number the paper prints from the second round of runs, with the fit and test rules. The ICMEM figure scripts read their tables from it. |
| `src/uq/rve_fft_aniso.py`, `rve_realistic_geometry.py` | Full stiffness per voxel (transversely isotropic walls), and the realistic cells: irregular centrelines, hollow walls, interphase shells. |
| `src/fe_rve/spike_icmem2_jobs.py`, `spike_icmem2_collect.py` | Second-round runs (one solve per job id, `list` prints them) and the collector that writes `results/rve_icmem2_*.json` with the stated fit and test rules. |
| `src/fe_rve/spike_icmem2_lanec.py`, `spike_icmem2_lanec_collect.py` | The realistic-tube build-up and line-up cells in this solver, and their collector. |
| `src/tests/` | Tests of the solver, geometry, mesh and closed forms. |
| `figures/style.py` | Shared plot style. |

## Figures in the paper

| Figure | Script |
|---|---|
| 1 Method and cell | `src/fe_rve/generate_fig_icmem2.py` (`method`) |
| 2 Straight tubes and the solved cells | `src/fe_rve/paper_fig_cell_atlas.py --merged` |
| 3 Mesh convergence | `src/fe_rve/generate_fig_icmem2.py` (`mesh_and_solvers`) |
| 4 Retention against voxel size | `src/fe_rve/generate_fig_icmem2.py` (`mesh_points`) |
| 5 Waviness | `src/fe_rve/generate_fig_icmem2.py` (`waviness`) |
| 6 Wavelength | `src/fe_rve/generate_fig_icmem2.py` (`wavelength`) |
| 7 Stress on the tubes, panel (a) | `src/fe_rve/render_wavy_stress_atomistic.py` |
| 8 Volume fraction and waviness | `src/fe_rve/generate_fig_icmem2.py` (`modulus_map`) |
| 9 Random arrangements | `src/fe_rve/generate_fig_icmem2.py` (`ensemble`) |
| 10 Cell size and the stiff tail | `src/fe_rve/generate_fig_icmem2.py` (`cell_size`) |
| 11 Baseline modulus under each choice | `src/fe_rve/generate_fig_icmem2.py` (`spread`) |

Figure 7(b), the second code of Fig. 3(b) and Table 2 (the "mG" column), and the finite-strain check use morphoGen
1.0.2 (Dirrenberger, GPL-3.0). morphoGen is not redistributed here and neither are the scripts that call it; their
outputs are in `results/rve_morphogen_checks.json`, `results/rve_kanit_*.json` and `results/rve_icmem2_lanec.json`.
The earlier figure scripts (`paper_fig*.py`) are kept for the first version of the paper.

## Running

Python 3.11 or later.

```
pip install -r requirements.txt
PYTHONPATH=. python -m src.fe_rve.paper_fig08_ensemble        # a figure, from results/ (seconds)
PYTHONPATH=. python -m src.fe_rve.spike_fft_rigor             # a production run (minutes to hours)
```

Tests (189, about ten minutes): `PYTHONPATH=. python -m pytest -q src/tests`

Figures are written to `figures/out/`; caches to `cache/`. Both are created on first use and are
not tracked.

## Licence

MIT. See `LICENSE`.
