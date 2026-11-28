"""Paper figure F2: verification of the spectral solver on straight aligned fibers.

(a) The solved axial modulus against the three closed forms, across volume fraction.
(b) The same comparison as a deviation in percent, because on the scale of (a) every
    curve lies on the next and the figure would show agreement without showing how much.
    The rule of mixtures and Mori-Tanaka sit near 0.03%; Halpin-Tsai sits near 1.4%, which
    is the known offset of that model and not solver error.

Analytical curves are closed-form and evaluated densely for (a); the deviations in (b)
use the closed-form values stored beside each solve in results/rve_fft_rigor.json.

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig02_verification
Output: figures/out/F02-verification.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel, save_figure
from src.uq.micromechanics import halpin_tsai_modulus
from src.uq.mori_tanaka import mori_tanaka_modulus_aligned

ROOT = Path(__file__).parents[2]
RIGOR = ROOT / "results" / "rve_fft_rigor.json"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"
E_F, NU_F, E_M, NU_M = 1000.0, 0.2, 3.023, 0.35
AR = 1e4  # continuous through-fiber -> effectively infinite aspect ratio

# (label, key in the results file, line style, marker, colour key)
MODELS = (
    ("Rule of mixtures", "rom", "-", "o", "cat_green"),
    ("Mori-Tanaka", "mori_tanaka_aligned", "--", "s", "cat_blue"),
    ("Halpin-Tsai", "halpin_tsai", ":", "^", "cat_red"),
)


def main() -> None:
    sweep = json.loads(RIGOR.read_text())["vf_sweep"]
    rows = [sweep[k] for k in sorted(sweep, key=float)]
    vf_pts = np.array([r["vf"] for r in rows])
    e1_pts = np.array([r["fft_e1"] for r in rows])

    vf = np.linspace(0.0, 0.135, 200)
    curves = {
        "rom": vf * E_F + (1 - vf) * E_M,
        "mori_tanaka_aligned": mori_tanaka_modulus_aligned(E_F, NU_F, E_M, NU_M, vf, AR),
        "halpin_tsai": halpin_tsai_modulus(E_F, E_M, vf, AR),
    }

    apply_style(**PEJ_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 2.7),
                                   gridspec_kw={"wspace": 0.32})

    for label, key, ls, _, colour in MODELS:
        ax1.plot(vf, curves[key], ls, color=C[colour], lw=1.1, label=label)
    ax1.plot(vf_pts, e1_pts, "o", color=C["cat_black"], markersize=5, markerfacecolor="white",
             markeredgewidth=1.0, zorder=5, label="FFT-RVE")
    ax1.set_xlabel(r"volume fraction $V_f$")
    ax1.set_ylabel(r"axial modulus $E_1$ (GPa)")
    ax1.legend(loc="upper left", frameon=False, fontsize=fs("legend"))
    label_panel(ax1, "a", title="Solved against closed forms")

    for label, key, ls, marker, colour in MODELS:
        dev = 100.0 * np.abs(e1_pts - np.array([r[key] for r in rows])) / e1_pts
        ax2.plot(vf_pts, dev, ls, marker=marker, color=C[colour], lw=1.1, markersize=4.5,
                 markerfacecolor="white", markeredgewidth=1.0, label=label)
        print(f"{label:18s} deviation {dev.min():.3f} to {dev.max():.3f} %")
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 5)
    ax2.set_yticks((0.01, 0.1, 1.0), labels=("0.01", "0.1", "1"))
    ax2.set_xlabel(r"volume fraction $V_f$")
    ax2.set_ylabel(r"deviation of FFT-RVE (%)")
    ax2.legend(loc="center right", frameon=False, fontsize=fs("legend"))
    label_panel(ax2, "b", title="Deviation from each")

    save_figure(fig, OUT_DIR / "F02-verification", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
