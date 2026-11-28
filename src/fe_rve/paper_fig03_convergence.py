"""Paper figure F3: mesh convergence of the wavy axial modulus, spectral against voxel FE.

Same geometry for both schemes (w = 0.2, V_f ~ 0.07, seed 2026).

(a) E1 against mesh spacing h = 1/n, with each series' fitted law E1 = E_inf + C h^p drawn
    through to h = 0. Neither series has reached a plateau at its finest mesh, so the
    figure does not claim one.
(b) The fitted limit E_inf as meshes are added, coarsest first. This is the evidence: the
    spectral limit stays within about a gigapascal of itself (11.7, 12.9, 12.3, 12.3 GPa),
    while the voxel limit wanders between 1.8 and 20 GPa and at one stage falls below the
    modulus of the neat matrix.

The spectral series gained a sixth mesh, n = 80, on 2026-10-07 (spike_fft_mesh_check_n80.py),
solved as a test after Schneider 2023 was read: theory gives first order, the five-mesh fit
gave 1.84. The five-mesh fits predicted 12.98 GPa (order free) and 12.45 GPa (first order)
at n = 80; the solve gave 12.94. main() prints that comparison.

Until 2026-10-06 panel (b) showed the transverse modulus, where both schemes converge, and
panel (a) carried a band labelled "FFT converges". That stated the conclusion without
showing why; the transverse values now sit in the convergence table.

The fit is least squares on E_inf, C and p. On the five meshes of the frozen series it
reproduces the Richardson values in the results files (12.33 GPa at p = 1.84 spectral;
8.85 GPa at p = 1.24 voxel), which main() checks before the sixth mesh is added.

Read-only plotting from cached JSON (no solves):
  results/rve_richardson_iterative.json  -- voxel FE, n = 16..40
  results/rve_fft_supersample.json       -- FFT Willot (supersample 4), n = 24..64
  results/rve_fft_supersample_n80.json   -- the same series at n = 80

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig03_convergence
Output: figures/out/F03-convergence.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel, save_figure

ROOT = Path(__file__).parents[2]
RES = ROOT / "results"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"

E_MATRIX = 3.023           # GPa, neat PLA; a fitted limit below this is unphysical
LIMIT, LIMIT_HALF = 12.0, 1.5   # GPa, the frozen spectral limit (RESULTS-FROZEN section 2)
MIN_POINTS = 3             # fewest meshes a three-parameter fit can use


def _series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    pts = json.loads(path.read_text())["points"]
    ns = sorted(int(n) for n in pts)
    return np.array(ns, dtype=float), np.array([pts[str(n)]["e1"] for n in ns])


def fit_limit(h: np.ndarray, e: np.ndarray) -> tuple[float, float, float]:
    """Least-squares (E_inf, C, p) for E = E_inf + C h^p."""
    res = least_squares(
        lambda x: x[0] + x[1] * h ** x[2] - e,
        x0=[0.8 * e[-1], (e[0] - e[-1]) / h[0], 1.5],
        bounds=([-50.0, 0.0, 0.3], [e[-1], 1e6, 4.0]),
    )
    return tuple(res.x)


def cumulative_limits(n: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fitted E_inf using the coarsest k meshes, for k = MIN_POINTS .. all."""
    ks = range(MIN_POINTS, len(n) + 1)
    return n[[k - 1 for k in ks]], np.array([fit_limit(1.0 / n[:k], e[:k])[0] for k in ks])


def main() -> None:
    fe_n, fe_e = _series(RES / "rve_richardson_iterative.json")
    ff_n, ff_e = _series(RES / "rve_fft_supersample.json")
    fe_fit, ff_fit5 = fit_limit(1 / fe_n, fe_e), fit_limit(1 / ff_n, ff_e)
    frozen_ff = json.loads((RES / "rve_fft_supersample.json").read_text())["richardson"]
    frozen_fe = json.loads((RES / "rve_richardson_iterative.json").read_text())
    assert abs(ff_fit5[0] - frozen_ff["e1_inf_free"]) < 0.05, "spectral fit drifted from frozen"
    assert abs(fe_fit[0] - frozen_fe["E1_inf_free"]) < 0.05, "voxel fit drifted from frozen"

    # the sixth mesh, solved as a test of the two fits to the first five
    check = json.loads((RES / "rve_fft_supersample_n80.json").read_text())
    h_check = 1.0 / check["n"]
    slope, intercept = np.polyfit(1 / ff_n, ff_e, 1)
    print(f"n = {check['n']}: solved {check['e1']:.2f} GPa; five-mesh fits predicted "
          f"{ff_fit5[0] + ff_fit5[1] * h_check ** ff_fit5[2]:.2f} (order free) and "
          f"{intercept + slope * h_check:.2f} (first order)")
    ff_n, ff_e = np.append(ff_n, check["n"]), np.append(ff_e, check["e1"])
    ff_fit = fit_limit(1 / ff_n, ff_e)
    slope, intercept = np.polyfit(1 / ff_n, ff_e, 1)
    print(f"six meshes: limit {ff_fit[0]:.2f} GPa at order {ff_fit[2]:.2f}; "
          f"first-order limit {intercept:.2f} GPa")

    fe_k, fe_lim = cumulative_limits(fe_n, fe_e)
    ff_k, ff_lim = cumulative_limits(ff_n, ff_e)
    print("spectral limits as meshes are added:", np.round(ff_lim, 2), "finest n", ff_k)
    print("voxel    limits as meshes are added:", np.round(fe_lim, 2), "finest n", fe_k)

    apply_style(**PEJ_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 2.8),
                                   gridspec_kw={"wspace": 0.30})
    voxel = dict(color=C["cat_blue"], marker="s", markersize=4.5, markerfacecolor="white",
                 markeredgewidth=1.0, lw=1.1)
    spectral = dict(color=C["cat_black"], marker="o", markersize=4.5, lw=1.1)

    # ── (a) the two series, with their fitted laws drawn through to h = 0 ──
    hs = np.linspace(0.0, 0.066, 200)
    for (e_inf, c, p), colour in ((fe_fit, C["cat_blue"]), (ff_fit, C["cat_black"])):
        ax1.plot(hs, e_inf + c * hs ** p, color=colour, lw=0.7, ls=(0, (4, 2)))
    ax1.plot(1 / fe_n, fe_e, ls="none", label="voxel FE", **voxel)
    ax1.plot(1 / ff_n, ff_e, ls="none", label="spectral (FFT)", **spectral)
    ax1.errorbar([0.0], [LIMIT], yerr=[LIMIT_HALF], color=C["cat_red"], marker="_",
                 markersize=7, capsize=2.5, lw=1.1, clip_on=False, zorder=6)
    ax1.annotate(rf"${LIMIT:g} \pm {LIMIT_HALF:g}$ GPa", xy=(0.0, LIMIT), xytext=(0.011, 4.2),
                 fontsize=fs("annotation"), color=C["cat_red"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=C["cat_red"], lw=0.6,
                                 shrinkA=1, shrinkB=3))
    ax1.set_xlim(-0.002, 0.066)
    ax1.set_ylim(0, 40)
    ax1.set_xlabel(r"voxel size $h/d = 12/n$")
    ax1.set_ylabel(r"axial modulus $E_1$ (GPa)")
    ax1.legend(loc="upper left", frameon=False, fontsize=fs("legend"))
    label_panel(ax1, "a", title="Refinement")

    # ── (b) how far each fitted limit moves as meshes are added ──
    ax2.axhline(E_MATRIX, color=C["rule"], lw=0.7, ls=":")
    ax2.text(81.0, E_MATRIX - 0.5, "neat matrix", ha="right", va="top",
             fontsize=fs("annotation"), color=C["sub"])
    ax2.axhspan(LIMIT - LIMIT_HALF, LIMIT + LIMIT_HALF, color=C["cat_red"], alpha=0.10, lw=0)
    ax2.plot(fe_k, fe_lim, label="voxel FE", **voxel)
    ax2.plot(ff_k, ff_lim, label="spectral (FFT)", **spectral)
    ax2.set_xlim(22, 83)
    ax2.set_ylim(0, 22)
    ax2.set_xticks((24, 32, 40, 48, 64, 80))
    ax2.minorticks_off()
    ax2.set_xlabel("finest mesh included, $n$")
    ax2.set_ylabel(r"fitted limit $E_\infty$ (GPa)")
    ax2.legend(loc="upper right", frameon=False, fontsize=fs("legend"))
    label_panel(ax2, "b", title="Stability of the fitted limit")

    save_figure(fig, OUT_DIR / "F03-convergence", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
