"""Build the eleven figures of the PEJ manuscript, in paper order.

This list is the single place that says which figures are in the paper and in what order.
The number in a script's name, the number in its output file and the figure number in the
manuscript are the same number. Anything not listed here is not in the paper; its image is
under figures/out/extra/.

Run:  PYTHONPATH=. python -m src.fe_rve.build_paper_figures          all eleven
      PYTHONPATH=. python -m src.fe_rve.build_paper_figures 4 9      only those
      PYTHONPATH=. python -m src.fe_rve.build_paper_figures --list   print the list

F01, F04 and F06 render 3D scenes and take a minute or two each; the rest are instant.
F09 needs results/rve_fft_cov_control.json to hold all twelve control solves.
"""
from __future__ import annotations

import importlib
import sys

# (number, module under src.fe_rve, output stem in figures/out, what it shows)
PAPER_FIGURES: tuple[tuple[int, str, str, str], ...] = (
    (1, "paper_fig01_geometry", "F01-geometry", "the method, the cell, the definition of w, the two meshes"),
    (2, "paper_fig02_verification", "F02-verification", "solver against closed forms"),
    (3, "paper_fig03_convergence", "F03-convergence", "mesh refinement, stability of the limit"),
    (4, "paper_fig04_waviness", "F04-waviness", "loss with waviness; Bradshaw; Stein and Wardle"),
    (5, "paper_fig05_wavelength_ratio", "F05-wavelength-ratio", "retention against lambda/d"),
    (6, "paper_fig06_stress_field", "F06-stress-field", "von Mises stress on the tubes"),
    (7, "paper_fig07_modulus_map", "F07-modulus-map", "modulus over V_f and w"),
    (8, "paper_fig08_ensemble", "F08-ensemble", "scatter over 24 arrangements"),
    (9, "paper_fig09_dispersion", "F09-dispersion", "per-tube dispersion against its control"),
    (10, "paper_fig10_uncertainty_budget", "F10-uncertainty-budget", "sources of spread, ranked"),
    (11, "paper_fig11_tube_modulus", "F11-tube-modulus", "solid tube against measured systems"),
)


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for n, module, out, what in PAPER_FIGURES:
            print(f"Figure {n:2d}  {out:24s} {module}.py   {what}")
        return 0
    wanted = {int(a) for a in argv} or {n for n, *_ in PAPER_FIGURES}
    unknown = wanted - {n for n, *_ in PAPER_FIGURES}
    if unknown:
        print(f"no such paper figure: {sorted(unknown)}")
        return 2
    failed = []
    for n, module, out, _ in PAPER_FIGURES:
        if n not in wanted:
            continue
        print(f"── Figure {n}: {out}", flush=True)
        try:
            importlib.import_module(f"src.fe_rve.{module}").main()
        except SystemExit as stop:          # a figure waiting on data says so and stops
            failed.append((n, str(stop)))
            print(f"   skipped: {stop}", flush=True)
    for n, why in failed:
        print(f"Figure {n} not built: {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
