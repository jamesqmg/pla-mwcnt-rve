"""Meeting figure (not in the paper): the slab RVE-size study and the stiff-tail mesh check.

(a) mean E1 at Vf 0.07 against slab width with 95% intervals; band = pooled 24d and 32d mean
+-0.5 GPa (the margin fixed before the runs). (b) cell-to-cell sd against fibre count, log-log,
with the N^-1/2 slope. (c) the five tail-check cells on the coarse and the finer mesh.
Data: results/rve_kanit_slab_analysis.json, rve_kanit_tail.json, rve_fft_mc_ensemble.json.

Run:  PYTHONPATH=. python -m src.fe_rve.generate_fig_slab_check
Output: figures/out/extra/fig-slab-check.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, save_figure

ROOT = Path(__file__).parents[2]
RES = ROOT / "results"
OUT = ROOT / "figures" / "out" / "extra" / "fig-slab-check"
SLOPE, VF = 147.0, 0.07          # Vf adjustment applied to the 12d slab only, as pre-registered


def main(out: Path = OUT, count_label: str = "fibres across the slab",
         titles: tuple[str, str, str] = ("", "", ""), height: float = 2.6) -> None:
    """titles and count_label let the ICMEM copy (generate_fig_icmem) name panels and say "tubes"."""
    a = json.loads((RES / "rve_kanit_slab_analysis.json").read_text())
    tail = json.loads((RES / "rve_kanit_tail.json").read_text())["cells"]
    frozen = {r["seed"]: r["e1"] for r in json.loads((RES / "rve_fft_mc_ensemble.json").read_text())["realizations"]}
    w = list(a["per_width"].values())
    width = np.array([v["width_d"] for v in w])
    mean = np.array([v["e1_mean"] for v in w])
    mean[0] = a["delta"]["mu39_adjusted"]
    half = 1.96 * np.array([v["e1_se"] for v in w])
    sd = np.array([v["e1_sd"] for v in w])
    N = np.array([v["N_fibres"] for v in w], float)
    ref = a["mu_inf"]["mu_inf"]

    apply_style(**PEJ_STYLE)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(PAGE_FULL_W, height), layout="constrained")
    ax1.axhspan(ref - 0.5, ref + 0.5, color=C["steel_300"], lw=0, alpha=0.5)
    ax1.axhline(ref, color=C["rule"], lw=0.8, ls="--")
    ax1.errorbar(width, mean, yerr=half, color=C["cat_blue"], marker="o", ms=4, lw=0, elinewidth=1, capsize=2)
    ax1.set_ylim(12.8, 14.5)
    ax1.set_xticks([12, 16, 24, 32])
    ax1.set_xlabel("slab width (tube diameters)")
    ax1.set_ylabel(r"mean $E_1$ (GPa)")
    ax1.text(32, ref - 0.44, r"$\pm$0.5 GPa margin", ha="right", fontsize=fs("annotation"), color=C["ink"])

    guide = sd[0] * np.sqrt(N[0] / N)
    ax2.plot(N, guide, color=C["rule"], lw=0.8, ls="--")
    ax2.plot(N, sd, color=C["cat_blue"], marker="o", ms=4, lw=1)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(N, [f"{int(n)}" for n in N])
    ax2.set_yticks([0.2, 0.4, 0.8], ["0.2", "0.4", "0.8"])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel(count_label)
    ax2.set_ylabel(r"sd of $E_1$ between cells (GPa)")
    ax2.text(N[-1], guide[-1] * 1.12, r"$N^{-1/2}$", ha="right", fontsize=fs("annotation"), color=C["ink"])

    stiff = {2030, 2040}
    for row in tail["12d_n56"]:
        s, col = row["seed"], C["cat_red"] if row["seed"] in stiff else C["cat_black"]
        ax3.plot([0, 1], [frozen[s], row["e1"]], color=col, marker="o", ms=4, lw=1)
    ax3.set_xlim(-0.25, 1.25)
    ax3.set_xticks([0, 1], ["coarse\n(40)", "fine\n(56)"])
    ax3.set_xlabel("voxels per side, 12d cube")
    ax3.set_ylabel(r"$E_1$ of one cell (GPa)")
    ax3.plot([], [], color=C["cat_red"], marker="o", ms=4, label="stiffest cells")
    ax3.plot([], [], color=C["cat_black"], marker="o", ms=4, label="typical cells")
    ax3.legend(frameon=False, fontsize=fs("annotation"), loc="upper right")

    for ax, tag, title in zip((ax1, ax2, ax3), "abc", titles):
        ax.set_title(f"({tag}) {title}".rstrip(), loc="left", fontsize=fs("annotation"), fontweight="bold")
    save_figure(fig, out, formats=("png", "pdf"))


if __name__ == "__main__":
    main()
