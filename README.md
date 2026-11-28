# pla-mwcnt-rve

Code and results for *Stiffness Lost to Nanotube Waviness in FDM-Printed PLA/MWCNT Nanocomposites:
A Geometry-Only Upper Bound from FFT-Homogenised RVE Modelling* (ICMEM 2027).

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
| `src/tests/` | Tests of the solver, geometry, mesh and closed forms. |
| `figures/style.py` | Shared plot style. |

## Figures in the paper

| Figure | Script |
|---|---|
| 1 Method and cell | `src/fe_rve/paper_fig01_geometry.py` |
| 2 Verification, straight tubes | `src/fe_rve/generate_fig_icmem.py` (`verification`) |
| 3 Mesh convergence | `src/fe_rve/generate_fig_icmem.py` (`solvers`) |
| 4 Effect of waviness | `src/fe_rve/paper_fig04_waviness.py` |
| 5 Stress on the tubes, panel (a) | `src/fe_rve/paper_fig06_stress_field.py` |
| 6 Volume fraction and waviness | `src/fe_rve/paper_fig07_modulus_map.py` |
| 7 Random arrangements | `src/fe_rve/paper_fig08_ensemble.py` |
| 8 Uncertainty budget | `src/fe_rve/paper_fig10_uncertainty_budget.py` |
| 9 Cell size and the stiff tail | `src/fe_rve/generate_fig_slab_check.py` |

Figure 5(b) and the independent check of Section 4 use morphoGen 1.0.2 (Dirrenberger et al.,
GPL-3.0). morphoGen is not redistributed here and neither are the scripts that call it; its outputs
are in `results/rve_morphogen_checks.json` and `results/rve_kanit_*.json`.

## Running

Python 3.11 or later.

```
pip install -r requirements.txt
PYTHONPATH=. python -m src.fe_rve.paper_fig08_ensemble        # a figure, from results/ (seconds)
PYTHONPATH=. python -m src.fe_rve.spike_fft_rigor             # a production run (minutes to hours)
```

Tests (165, about seven minutes): `PYTHONPATH=. python -m pytest -q src/tests`

Figures are written to `figures/out/`; caches to `cache/`. Both are created on first use and are
not tracked.

## Licence

MIT. See `LICENSE`.
