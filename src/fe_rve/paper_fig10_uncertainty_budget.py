"""Paper figure F9: the sources of spread in E1 at w = 0.2, ranked.

One bar per source, each a standard deviation (or a stated half-width) in GPa, so the
dominant term is visible at a glance. The MELAB playbook's "rank the uncertainties and
name the dominant one", applied to the RVE.

  - per-fibre waviness dispersion: the s.d. of E1 across 12 arrangements at each CoV
    (results/rve_fft_cov_sweep.json, rve_fft_waviness_dispersion.json)
  - mesh extrapolation: the +/- 1.5 GPa band on the Richardson limit. This half-width is
    a frozen judgment that spans both supersample settings (RESULTS-FROZEN section 2),
    so it is a named constant here and not recomputed.
  - arrangement, one cell: the s.d. over the N = 24 ensemble at fixed w
  - arrangement, mean of 24: the standard error of that ensemble mean

Within-level standard deviations only. The shift of the dispersed MEAN against the
fixed-w baseline is deliberately absent: the two differ in n_waves mix and seed set as
well as in CoV, so that shift is not a clean single-cause number.

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig10_uncertainty_budget
Output: figures/out/F10-uncertainty-budget.png and .pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures.style import C, PEJ_STYLE, apply_style, fs, save_figure
from src.fe_rve.paper_fig09_dispersion import load

OUT_DIR = Path(__file__).parents[2] / "figures" / "out"

MESH_HALF_WIDTH_GPA = 1.5   # RESULTS-FROZEN section 2: Richardson limit 12 +/- 1.5 GPa


def budget() -> list[tuple[str, float]]:
    """(label, spread in GPa), unsorted."""
    data = load()
    base = data[0.0]
    rows = [(f"waviness dispersion, CoV {cov:.2f}", float(v.std(ddof=1)))
            for cov, v in data.items() if cov > 0]
    rows.append(("mesh extrapolation", MESH_HALF_WIDTH_GPA))
    rows.append(("arrangement, one cell", float(base.std(ddof=1))))
    rows.append((f"arrangement, mean of {base.size}",
                 float(base.std(ddof=1) / np.sqrt(base.size))))
    return rows


def main() -> None:
    rows = sorted(budget(), key=lambda r: r[1])
    labels = [r[0] for r in rows]
    vals = np.array([r[1] for r in rows])
    for lab, v in reversed(rows):
        print(f"{lab:36s} {v:.3f} GPa")

    apply_style(**PEJ_STYLE)
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    # one colour per kind of source: physical dispersion, numerical, arrangement
    kind = {"waviness": "cat_red", "mesh": "cat_blue", "arrangement": "cat_green"}
    colors = [C[kind[lab.split()[0].rstrip(",")]] for lab in labels]
    bars = ax.barh(labels, vals, color=colors, height=0.62, linewidth=0)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=fs("annotation"), color=C["dark"])
    ax.set_xlabel(r"spread in $E_1$ at $w = 0.2$ (GPa)")
    ax.set_xlim(0, vals.max() * 1.16)
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.minorticks_off()
    save_figure(fig, OUT_DIR / "F10-uncertainty-budget", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
