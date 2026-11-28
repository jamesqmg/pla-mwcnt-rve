"""Paper figure F10: the knockdown at fixed waviness depends on the wavelength-to-diameter ratio.

Every frozen wavy result sits at lambda/d = 4 (three waves in a cell of 12, tube diameter 1).
This figure holds w = 0.2 and varies lambda/d, and it is what makes the comparison with
Bradshaw et al. 2003 (lambda/d = 100) honest: the two are not at the same wavelength ratio,
and the retention falls from about 0.35 to about 0.09 across the range solved here.

Retention is E1 over the straight-fiber modulus at the same volume fraction, the latter by
the rule of mixtures, which the solver reproduces to 0.03% (figure F2).

Sources, all read-only:
  results/rve_fft_wavelength_sweep.json  lambda/d = 3, 6, 12, two arrangements each
  results/rve_fft_mc_ensemble.json       lambda/d = 4, the frozen N = 24 ensemble
  results/rve_fft_rigor.json (rve_size)  lambda/d = 2.67 and 5.33, from cells of 8 and 16;
                                         drawn hollow because the cell size differs too

The top axis gives a/d = w * lambda/d. Below a/d of about 0.5 the tube never leaves its own
axis, so a straight load path survives through it; that is the stubby end of the curve.

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig05_wavelength_ratio
Output: figures/out/F05-wavelength-ratio.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures.style import C, PEJ_STYLE, apply_style, fs, save_figure

ROOT = Path(__file__).parents[2]
RES = ROOT / "results"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"

E_F, E_M = 1000.0, 3.023        # GPa, as solved
W = 0.2
LAMBDA_OVER_D_FROZEN = 4.0
# Bradshaw, Fisher & Brinson 2003, Fig. 9, solid curve at a/lambda = 0.2: E33/E_M about 4.1
# against 40.5 straight (lambda/d = 100, E_NT/E_M = 400, 10% volume fraction). Re-read from
# the PDF on 2026-10-06; see _archive/docs/benchmark-currency-2026-10-06.md.
BRADSHAW_LAMBDA_OVER_D, BRADSHAW_RETENTION = 100.0, 4.1 / 40.5


def retention(e1: float, vf: float) -> float:
    return e1 / (vf * E_F + (1.0 - vf) * E_M)


def load() -> dict[str, list[tuple[float, float]]]:
    """(lambda/d, retention) pairs, grouped by where they came from."""
    out: dict[str, list[tuple[float, float]]] = {"sweep": [], "ensemble": [], "other_cells": []}
    sweep = RES / "rve_fft_wavelength_sweep.json"
    if sweep.exists():
        out["sweep"] = [(r["lambda_over_d"], retention(r["e1"], r["vf"]))
                        for r in json.loads(sweep.read_text())["realizations"]]
    ens = json.loads((RES / "rve_fft_mc_ensemble.json").read_text())["realizations"]
    out["ensemble"] = [(LAMBDA_OVER_D_FROZEN, retention(r["e1"], r["vf"])) for r in ens]
    size = json.loads((RES / "rve_fft_rigor.json").read_text())["rve_size"]
    for key, wavelength in (("domain_8", 8.0 / 3.0), ("domain_16", 16.0 / 3.0)):
        out["other_cells"].append((wavelength, retention(size[key]["e1"], size[key]["vf"])))
    return out


def main() -> None:
    data = load()
    ens = np.array([r for _, r in data["ensemble"]])
    by_ratio: dict[float, list[float]] = {}
    for x, r in data["sweep"]:
        by_ratio.setdefault(x, []).append(r)
    for x in sorted(by_ratio):
        print(f"lambda/d = {x:5.2f}: retention {np.mean(by_ratio[x]):.3f} "
              f"(n = {len(by_ratio[x])}, {np.round(by_ratio[x], 3)})")
    print(f"lambda/d =  4.00: retention {ens.mean():.3f} +- {ens.std(ddof=1):.3f} (n = {ens.size})")
    for x, r in data["other_cells"]:
        print(f"lambda/d = {x:5.2f}: retention {r:.3f} (other cell size)")

    apply_style(**PEJ_STYLE)
    fig, ax = plt.subplots(figsize=(4.4, 3.0))

    xs = sorted(by_ratio) + [LAMBDA_OVER_D_FROZEN]
    ys = [float(np.mean(by_ratio[x])) for x in sorted(by_ratio)] + [float(ens.mean())]
    order = np.argsort(xs)
    ax.plot(np.array(xs)[order], np.array(ys)[order], color=C["cat_black"], lw=1.1, zorder=2)
    if data["sweep"]:
        sx, sy = zip(*data["sweep"], strict=True)
        ax.plot(sx, sy, "o", color=C["cat_black"], markersize=4.5, zorder=3, label="this work, cell of 12")
    ax.errorbar([LAMBDA_OVER_D_FROZEN], [ens.mean()], yerr=[ens.std(ddof=1)], color=C["cat_black"],
                marker="o", markersize=4.5, capsize=2.5, lw=1.0, zorder=3)
    ox, oy = zip(*data["other_cells"], strict=True)
    ax.plot(ox, oy, "^", color=C["cat_green"], markersize=4.5, markerfacecolor="white",
            markeredgewidth=1.0, zorder=3, label="this work, cells of 8 and 16")
    ax.plot([BRADSHAW_LAMBDA_OVER_D], [BRADSHAW_RETENTION], "s", color=C["cat_blue"],
            markersize=6, markerfacecolor="none", markeredgewidth=1.1,
            label="Bradshaw et al. (2003)")
    ax.annotate("baseline of this paper", xy=(LAMBDA_OVER_D_FROZEN, ens.mean()),
                xytext=(7.5, 0.27), fontsize=fs("annotation"), color=C["cat_red"], ha="left",
                arrowprops=dict(arrowstyle="-", color=C["cat_red"], lw=0.6, shrinkA=1, shrinkB=4))

    ax.set_xscale("log")
    ax.set_xlim(2, 150)
    ax.set_ylim(0, 0.42)
    ax.set_xticks((2, 3, 4, 6, 12, 30, 100), labels=("2", "3", "4", "6", "12", "30", "100"))
    ax.set_xlabel(r"wavelength over diameter $\lambda/d$")
    ax.set_ylabel(rf"retention $E_1/E_1(0)$ at $w = {W:g}$")
    ax.legend(loc="upper right", frameon=False, fontsize=fs("legend"))

    top = ax.secondary_xaxis("top", functions=(lambda x: W * x, lambda a: a / W))
    top.set_xticks((0.5, 1, 2, 5, 20), labels=("0.5", "1", "2", "5", "20"))
    top.set_xlabel(r"amplitude over diameter $a/d$", fontsize=fs("axis_label", "axis"))
    top.tick_params(labelsize=fs("tick", "axis"), direction="in")
    ax.tick_params(axis="x", which="both", top=False)

    save_figure(fig, OUT_DIR / "F05-wavelength-ratio", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
