"""Paper figure F7: arrangement scatter at fixed waviness, N = 24.

Merges the two ensemble figures into the one the manuscript has room for:

(a) The distribution of E1 over the 24 arrangements, every realization shown as a rug
    tick. The two stiff arrangements are marked, because the skew is a statement about
    arrangement sensitivity and not noise (RESULTS-FROZEN section 4).
(b) The running mean in as-run seed order, inside the 5 to 95% envelope over random
    orderings, so the flattening is seen to belong to the ensemble and not to the order.

Supersedes generate_fig_uq_distribution.py and generate_fig_mc_ensemble_convergence.py
for the paper; both stay for the deck. Data: results/rve_fft_mc_ensemble.json.

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig08_ensemble
Output: figures/out/F08-ensemble.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel, save_figure
from src.fe_rve.generate_fig_mc_ensemble_convergence import N_SHUFFLE, SEED, _running

ROOT = Path(__file__).parents[2]
MC = ROOT / "results" / "rve_fft_mc_ensemble.json"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"

STIFF_SIGMA = 2.0   # an arrangement beyond mean + 2 s.d. is marked as stiff


def _panel_distribution(ax, e1: np.ndarray) -> None:
    m, s = e1.mean(), e1.std(ddof=1)
    stiff = e1 > m + STIFF_SIGMA * s
    ax.hist(e1, bins=10, density=True, color=C["steel_300"],
            edgecolor="white", linewidth=0.5)
    xs = np.linspace(e1.min() - 1.2 * s, e1.max() + 1.2 * s, 240)
    ax.plot(xs, gaussian_kde(e1)(xs), color=C["cat_black"], lw=1.2)
    ax.axvline(m, color=C["cat_red"], ls="--", lw=0.9, label=f"mean {m:.2f}")
    ax.axvline(np.median(e1), color=C["cat_blue"], ls=":", lw=0.9,
               label=f"median {np.median(e1):.2f}")
    rug = dict(marker="|", ls="none", markersize=7, markeredgewidth=0.9,
               transform=ax.get_xaxis_transform())
    ax.plot(e1[~stiff], np.full((~stiff).sum(), 0.03), color=C["ink"], alpha=0.7, **rug)
    ax.plot(e1[stiff], np.full(stiff.sum(), 0.03), color=C["cat_red"], **rug)
    ax.annotate(f"{int(stiff.sum())} stiff arrangements", xy=(e1[stiff].mean(), 0.07),
                xycoords=ax.get_xaxis_transform(), xytext=(0, 14),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=fs("annotation"), color=C["cat_red"])
    ax.text(0.97, 0.95, rf"${m:.2f} \pm {s:.2f}$ GPa" "\n" rf"CoV {100 * s / m:.1f}%, $N = {e1.size}$",
            transform=ax.transAxes, ha="right", va="top", fontsize=fs("annotation"),
            color=C["dark"])
    ax.set_xlabel(r"axial modulus $E_1$ (GPa)")
    ax.set_ylabel("probability density")
    ax.legend(loc="center right", frameon=False, fontsize=fs("annotation"), handlelength=1.6)


def _panel_running_mean(ax, e1: np.ndarray) -> None:
    mean_order, _ = _running(e1)
    rng = np.random.default_rng(SEED)
    shuffled = np.empty((N_SHUFFLE, e1.size))
    for i in range(N_SHUFFLE):
        shuffled[i], _ = _running(rng.permutation(e1))
    n = np.arange(1, e1.size + 1)
    lo, hi = np.percentile(shuffled, [5, 95], axis=0)
    ax.fill_between(n, lo, hi, color=C["steel_300"], lw=0,
                    label="5 to 95% over random orderings")
    ax.plot(n, mean_order, color=C["cat_black"], lw=1.3, label="as-run seed order")
    ax.axhline(e1.mean(), color=C["cat_red"], ls="--", lw=0.9)
    se = e1.std(ddof=1) / np.sqrt(e1.size)
    ax.text(0.97, 0.06, f"standard error {se:.2f} GPa", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=fs("annotation"), color=C["dark"])
    ax.set_xlabel("cells included, $N$")
    ax.set_ylabel(r"running mean $E_1$ (GPa)")
    ax.set_xlim(1, e1.size)
    ax.legend(loc="upper right", frameon=False, fontsize=fs("annotation"))


def main() -> None:
    e1 = np.array([r["e1"] for r in json.loads(MC.read_text())["realizations"]], dtype=float)
    apply_style(**PEJ_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 2.7),
                                   gridspec_kw={"wspace": 0.30})
    _panel_distribution(ax1, e1)
    _panel_running_mean(ax2, e1)
    label_panel(ax1, "a", title="Distribution over arrangements")
    label_panel(ax2, "b", title="Convergence of the mean")
    save_figure(fig, OUT_DIR / "F08-ensemble", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
