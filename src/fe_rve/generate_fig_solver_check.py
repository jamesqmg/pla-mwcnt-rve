"""Candidate ICMEM figure: axial modulus against voxel edge for three independent solvers.

Our spectral solver (frozen, supersample 4), morphoGen's hexahedral voxel FFT and morphoGen's
XFEM (interfaces cut the elements) on the same wavy cell (seed 2026, w = 0.2, 12d, lambda = 4d),
each with its free-order fit E1(h) = E_inf + C h^p, h = 12 / n. Our tetrahedral voxel FE
(three points) is drawn without a fit. The shaded band is the frozen 12 +/- 1.5 GPa.

Not in the paper: the ICMEM "no new solves" rule decides that (docs/slab-analysis-plan.md).
Data: results/rve_fft_supersample.json, rve_fft_supersample_n80.json, rve_morphogen_checks.json.

Run:  PYTHONPATH=. python -m src.fe_rve.generate_fig_solver_check
Output: figures/out/extra/fig-solver-check.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, save_figure

ROOT = Path(__file__).parents[2]
RES = ROOT / "results"
OUT = ROOT / "figures" / "out" / "extra" / "fig-solver-check"
DOMAIN = 12.0
FROZEN_E1, FROZEN_HALF = 12.0, 1.5
# limits quoted in docs/slab-analysis-plan.md; the figure must reproduce them
EXPECTED = {"ours": 12.27, "fft": 11.82, "xfem": 12.37}
Series = dict[int, float]


def law(h: np.ndarray, e_inf: float, c: float, p: float) -> np.ndarray:
    return e_inf + c * h**p


def fit(series: Series) -> tuple[float, float, float]:
    n = np.array(sorted(series), dtype=float)
    e1 = np.array([series[int(k)] for k in n])
    popt, pcov = curve_fit(law, DOMAIN / n, e1, p0=[12.0, 100.0, 1.8], maxfev=40000)
    return float(popt[0]), float(np.sqrt(pcov[0, 0])), float(popt[2])


def load() -> dict[str, Series]:
    mg = json.loads((RES / "rve_morphogen_checks.json").read_text())
    ours = json.loads((RES / "rve_fft_supersample.json").read_text())["points"]
    n80 = json.loads((RES / "rve_fft_supersample_n80.json").read_text())["e1"]
    out: dict[str, Series] = {"ours": {int(k): v["e1"] for k, v in ours.items()} | {80: n80},
                              "fft": {}, "xfem": {}, "fe": {}}
    for key, case in mg["cases"].items():
        if not key.startswith("w0.2_n"):
            continue
        n = int(key.split("_n")[1])
        out["fft"][n] = case["fft"]["e1_axial"]
        if "xfem" in case:
            out["xfem"][n] = case["xfem"]["e1_axial"]
    for key, case in mg["meta"]["ours_frozen"].items():
        if "voxel_fe_e1" in case:
            out["fe"][int(key.split("_n")[1])] = case["voxel_fe_e1"]
    return out


STYLE = {
    "ours": ("our spectral", C["cat_black"], "o", "-"),
    "fft": ("hex voxel FFT", C["cat_blue"], "s", "-"),
    "xfem": ("XFEM", C["cat_red"], "^", "-"),
}


def main() -> None:
    data = load()
    limits = {k: fit(data[k]) for k in STYLE}
    for k, want in EXPECTED.items():
        assert abs(limits[k][0] - want) < 0.03, (k, limits[k], want)

    apply_style(**PEJ_STYLE)
    fig, ax = plt.subplots(figsize=(PAGE_FULL_W * 0.62, 3.0))
    ax.axhspan(FROZEN_E1 - FROZEN_HALF, FROZEN_E1 + FROZEN_HALF, color=C["steel_300"], lw=0,
               label=r"frozen $12 \pm 1.5$ GPa")
    hh = np.linspace(0.0, 0.55, 200)
    for k, (label, col, mk, ls) in STYLE.items():
        n = np.array(sorted(data[k]), dtype=float)
        e1 = np.array([data[k][int(v)] for v in n])
        e_inf, se, p = limits[k]
        popt = curve_fit(law, DOMAIN / n, e1, p0=[e_inf, 100.0, p], maxfev=40000)[0]
        ax.plot(hh, law(hh, *popt), color=col, lw=0.8, ls=":")
        ax.plot(DOMAIN / n, e1, color=col, marker=mk, ms=4, lw=0,
                label=f"{label}: {e_inf:.2f} GPa, $p$ = {p:.2f}")
        ax.errorbar([0.0], [e_inf], yerr=[se], color=col, marker=mk, ms=5, mfc="white", capsize=2, lw=0.9)
    if data["fe"]:
        n = np.array(sorted(data["fe"]), dtype=float)
        ax.plot(DOMAIN / n, [data["fe"][int(v)] for v in n], color=C["rule"], marker="x", ms=4, lw=0.8,
                ls="--", label="our tetrahedral voxel FE")
    ax.set_xlim(-0.02, 0.55)
    ax.set_ylim(11, 28)
    ax.set_xlabel(r"voxel edge $h$ (tube diameters)")
    ax.set_ylabel(r"axial modulus $E_1$ (GPa)")
    ax.plot([], [], ls="none", marker="o", ms=5, mfc="white", color=C["ink"], label=r"open marker: limit at $h = 0$")
    ax.legend(loc="upper left", frameon=False, fontsize=fs("annotation"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, OUT, formats=("png", "pdf"))
    print({k: tuple(round(x, 3) for x in v) for k, v in limits.items()})


if __name__ == "__main__":
    main()
