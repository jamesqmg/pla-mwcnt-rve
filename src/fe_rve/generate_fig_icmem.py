"""Figures restyled for the ICMEM 2027 cut; the PEJ set is not touched.

verification: F02 with R^2 and the largest deviation beside each model name, names in the line
colours (adviser review, 2026-11-27). R^2 = 1 - SS_res/SS_tot with each closed form predicting the
four FFT points.
solvers: the three-solver mesh check, labelled for double-blind review (no "our").
cell_size: the slab RVE-size study and the stiff-tail check (generate_fig_slab_check), panels titled.
stress_pair: F06 (this work) beside morphoGen's hexahedral voxel FFT field on the baseline cell.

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
from src.fe_rve.generate_fig_slab_check import main as slab_figure
from src.fe_rve.generate_fig_solver_check import DOMAIN, EXPECTED, FROZEN_E1, FROZEN_HALF, fit, law, load
from src.fe_rve.paper_fig02_verification import AR, E_F, E_M, MODELS, NU_F, NU_M, RIGOR
from src.uq.micromechanics import halpin_tsai_modulus
from src.uq.mori_tanaka import mori_tanaka_modulus_aligned

ROOT = Path(__file__).parents[2]
OUT = ROOT / "figures" / "out"
FIGS = ROOT / "figures" / "out"


def colour_legend(legend: plt.Legend) -> None:
    for handle, text in zip(legend.legend_handles, legend.get_texts()):
        colour = handle.get_color()
        text.set_color(colour)


def verification() -> None:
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 2.7), gridspec_kw={"wspace": 0.32})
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
    save_figure(fig, OUT / "F02-verification", formats=("png", "pdf"))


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


def cell_size() -> None:
    slab_figure(out=OUT / "F08-cell-size", count_label="tubes across the slab",
                titles=("Cell size", "Scatter between cells", "Stiffest cells, finer grid"), height=2.3)


def stress_pair() -> None:
    panels = (
        (FIGS / "F06-stress-field.png", "(a) Spectral solver, this work"),
        (FIGS / "not-in-paper" / "fig-morphogen-stress-surface.png", "(b) Hexahedral voxel FFT, morphoGen"),
    )
    images = [_trim(plt.imread(path)) for path, _ in panels]
    aspects = [im.shape[1] / im.shape[0] for im in images]
    gap, title_h = 0.25, 0.22  # inches
    height = (PAGE_FULL_W - gap) / sum(aspects)  # equal heights across the full text width
    fig = plt.figure(figsize=(PAGE_FULL_W, height + title_h))
    left = 0.0
    for im, aspect, (_, title) in zip(images, aspects, panels):
        width = aspect * height
        ax = fig.add_axes((left / PAGE_FULL_W, 0, width / PAGE_FULL_W, height / (height + title_h)))
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=fs("annotation"), fontweight="bold")
        left += width + gap
    fig.savefig(OUT / "F05-stress-pair.png")
    plt.close(fig)


def _trim(img: np.ndarray, margin: int = 12) -> np.ndarray:
    """Cut the white border around a render so both panels can be set at equal height."""
    ink = (img[..., :3] < 0.97).any(axis=2)
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    return img[max(rows[0] - margin, 0): rows[-1] + margin, max(cols[0] - margin, 0): cols[-1] + margin]


if __name__ == "__main__":
    apply_style(**PEJ_STYLE)
    plt.rcParams["savefig.dpi"] = 400  # F03 is placed wider than drawn; keeps it >= 300 dpi (TTP)
    OUT.mkdir(parents=True, exist_ok=True)
    verification()
    solvers()
    cell_size()  # Fig. 5: paper_fig06_stress_field (a); panel (b) is a morphoGen render, not redistributed
