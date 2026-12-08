"""Figures restyled for the ICMEM 2027 cut; the PEJ set is not touched.

verification: F02 with R^2 and the largest deviation beside each model name, names in the line
colours (adviser review, 2026-11-27). R^2 = 1 - SS_res/SS_tot with each closed form predicting the
four FFT points.
solvers: the three-solver mesh check, labelled for double-blind review (no "our").
The cell-size figure (F08-cell-size) and the stress pair (F05-stress-pair) are drawn at print size by
generate_fig_icmem2, which owns those files.
geometry: F01 with "spread by source" for "ranked spread", since the paper does not rank the sources.

Run:  PYTHONPATH=. python -m src.fe_rve.generate_fig_icmem
Output: figures/out/
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel, save_figure
from src.fe_rve.generate_fig_solver_check import DOMAIN, EXPECTED, FROZEN_E1, FROZEN_HALF, fit, law, load
from src.fe_rve.paper_fig02_verification import AR, E_F, E_M, MODELS, NU_F, NU_M, RIGOR
from src.uq.micromechanics import halpin_tsai_modulus
from src.uq.mori_tanaka import mori_tanaka_modulus_aligned

ROOT = Path(__file__).parents[2]
OUT = ROOT / "figures" / "out"


def geometry() -> None:
    """F01 redrawn with one label changed. The PEJ figure keeps its own file."""
    from src.fe_rve import paper_fig01_geometry as f01  # pulls in pyvista, so only when needed

    f01.FLOW_STAGES = tuple(
        (head, tuple("spread by source" if t == "ranked spread" else t for t in lines), fill, edge)
        for head, lines, fill, edge in f01.FLOW_STAGES)
    f01.OUT_DIR = OUT
    f01.main()


def colour_legend(legend: plt.Legend) -> None:
    for handle, text in zip(legend.legend_handles, legend.get_texts()):
        colour = handle.get_color()
        text.set_color(colour)


def verification() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 2.7), gridspec_kw={"wspace": 0.32})
    draw_verification(ax1, ax2)
    save_figure(fig, OUT / "F02-verification", formats=("png", "pdf"))


def draw_verification(ax1: plt.Axes, ax2: plt.Axes) -> None:
    """The two straight-tube panels, also drawn at the top of the merged cell figure."""
    sweep = json.loads(RIGOR.read_text())["vf_sweep"]
    rows = [sweep[k] for k in sorted(sweep, key=float)]
    vf_pts = np.array([r["vf"] for r in rows])
    e1 = np.array([r["fft_e1"] for r in rows])
    vf = np.linspace(0.0, 0.135, 200)
    curves = {
        "rom": vf * E_F + (1 - vf) * E_M,
        "mori_tanaka_aligned": mori_tanaka_modulus_aligned(E_F, NU_F, E_M, NU_M, vf, AR),
        "halpin_tsai": halpin_tsai_modulus(E_F, E_M, vf, AR),
    }

    for label, key, ls, marker, colour in MODELS:
        pred = np.array([r[key] for r in rows])
        r2 = 1 - np.sum((e1 - pred) ** 2) / np.sum((e1 - e1.mean()) ** 2)
        dev = 100.0 * np.abs(e1 - pred) / e1
        print(f"{label}: R2={r2:.7f}, max dev {dev.max():.3f}%")
        ax1.plot(vf, curves[key], ls, color=C[colour], lw=1.1, label=f"{label} ($R^2$ = {r2:.4f})")
        ax2.plot(vf_pts, dev, ls, marker=marker, color=C[colour], lw=1.1, markersize=4.5,
                 markerfacecolor="white", markeredgewidth=1.0, label=label)
    ax1.plot(vf_pts, e1, "o", color=C["cat_black"], markersize=5, markerfacecolor="white",
             markeredgewidth=1.0, zorder=5, label="FFT-RVE")
    ax1.set_xlabel(r"volume fraction $V_f$")
    ax1.set_ylabel(r"axial modulus $E_1$ (GPa)")
    colour_legend(ax1.legend(loc="upper left", frameon=False, fontsize=fs("annotation"), handlelength=1.6))
    label_panel(ax1, "a", title="Solved against closed forms")
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 5)
    ax2.set_yticks((0.01, 0.1, 1.0), labels=("0.01", "0.1", "1"))
    ax2.set_xlabel(r"volume fraction $V_f$")
    ax2.set_ylabel(r"deviation of FFT-RVE (%)")
    colour_legend(ax2.legend(loc="center right", frameon=False, fontsize=fs("legend")))
    label_panel(ax2, "b", title="Deviation from each")


def solvers() -> None:
    data = load()
    style = {
        "ours": ("spectral, this work", C["cat_black"], "o"),
        "fft": ("hexahedral voxel FFT", C["cat_blue"], "s"),
        "xfem": ("XFEM", C["cat_red"], "^"),
    }
    fig, ax = plt.subplots(figsize=(PAGE_FULL_W * 0.78, 2.5))
    ax.axhspan(FROZEN_E1 - FROZEN_HALF, FROZEN_E1 + FROZEN_HALF, color=C["steel_300"], lw=0,
               label=r"quoted $12 \pm 1.5$ GPa")
    hh = np.linspace(0.0, 0.55, 200)
    for key, (name, colour, marker) in style.items():
        e_inf, se, p = fit(data[key])
        assert abs(e_inf - EXPECTED[key]) < 0.03, (key, e_inf)
        n = np.array(sorted(data[key]), dtype=float)
        e1 = np.array([data[key][int(v)] for v in n])
        popt = curve_fit(law, DOMAIN / n, e1, p0=[e_inf, 100.0, p], maxfev=40000)[0]
        ax.plot(hh, law(hh, *popt), color=colour, lw=0.8, ls=":")
        ax.plot(DOMAIN / n, e1, color=colour, marker=marker, ms=4, lw=0,
                label=f"{name}: {e_inf:.1f} GPa, $p$ = {p:.1f}")
        ax.errorbar([0.0], [e_inf], yerr=[se], color=colour, marker=marker, ms=5, mfc="white",
                    capsize=2, lw=0.9)
    n = np.array(sorted(data["fe"]), dtype=float)
    ax.plot(DOMAIN / n, [data["fe"][int(v)] for v in n], color=C["rule"], marker="x", ms=4, lw=0.8,
            ls="--", label="tetrahedral voxel FE, this work")
    ax.plot([], [], ls="none", marker="o", ms=5, mfc="white", color=C["ink"], label=r"open marker: limit at $h = 0$")
    ax.set_xlim(-0.02, 0.55)
    ax.set_ylim(11, 28)
    ax.set_yticks(range(12, 29, 4))
    ax.set_xlabel(r"voxel edge $h$ (tube diameters)")
    ax.set_ylabel(r"axial modulus $E_1$ (GPa)")
    ax.legend(loc="upper left", frameon=False, fontsize=fs("annotation"))
    save_figure(fig, OUT / "F03-solver-check", formats=("png", "pdf"))


if __name__ == "__main__":
    apply_style(**PEJ_STYLE)
    plt.rcParams["savefig.dpi"] = 400  # F03 is placed wider than drawn; keeps it >= 300 dpi (TTP)
    OUT.mkdir(parents=True, exist_ok=True)
    geometry()
    verification()
    solvers()
