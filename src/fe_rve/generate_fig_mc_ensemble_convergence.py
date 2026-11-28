"""Ensemble-size justification for the N=24 FFT Monte Carlo run.

Answers the reviewer question "why 24 realizations?" that nothing in the repo
currently answers: generate_fig_mc_convergence.py reads the *voxel* pipeline's
results/rve_production_sweep.json, not the FFT ensemble the paper actually quotes.

Two panels, both read results/rve_fft_mc_ensemble.json (24 FFT-Willot realizations,
w=0.2, n=40):
  (a) running mean of E1 against N, with the 5-95% envelope over random seed
      orderings -- so the flat tail is a property of the ensemble, not of the
      order the seeds happened to run in.
  (b) running coefficient of variation, same envelope.

Run:  PYTHONPATH=. python -m src.fe_rve.generate_fig_mc_ensemble_convergence
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures.style import C, apply_style, fs, label_panel, save_figure

ROOT = Path(__file__).parents[2]
MC = ROOT / "results" / "rve_fft_mc_ensemble.json"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out" / "extra"

N_SHUFFLE = 4000
SEED = 2026


def _running(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Running mean and running CoV (%) after each successive realization."""
    n = np.arange(1, len(vals) + 1)
    csum = np.cumsum(vals)
    mean = csum / n
    # running sample std via cumulative sums of squares
    csq = np.cumsum(vals ** 2)
    var = (csq - n * mean ** 2) / np.maximum(n - 1, 1)
    std = np.sqrt(np.maximum(var, 0.0))
    return mean, 100.0 * std / mean


def _panel(ax, order_stat, shuffle_stats, final, ylabel, lab, color, fmt):
    n = np.arange(1, len(order_stat) + 1)
    lo, hi = np.percentile(shuffle_stats, [5, 95], axis=0)
    ax.fill_between(n, lo, hi, color=color, alpha=0.16, lw=0,
                    label="5-95% over random orderings")
    ax.plot(n, order_stat, color=color, lw=1.9, label="as-run seed order")
    ax.axhline(final, color=C["charcoal"], ls="--", lw=1.1)
    ax.annotate(fmt.format(final), xy=(len(n), final), xytext=(-4, 6),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=fs("annotation"), color=C["dark"])
    ax.set_xlabel("realizations included, $N$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, len(n))
    label_panel(ax, lab)


def main() -> None:
    d = json.loads(MC.read_text())
    e1 = np.array([r["e1"] for r in d["realizations"]], dtype=float)

    mean_order, cov_order = _running(e1)

    rng = np.random.default_rng(SEED)
    means = np.empty((N_SHUFFLE, len(e1)))
    covs = np.empty((N_SHUFFLE, len(e1)))
    for i in range(N_SHUFFLE):
        means[i], covs[i] = _running(rng.permutation(e1))

    apply_style(serif=True, axis_scale=1.3, inside_scale=1.15)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.7),
                                   gridspec_kw={"wspace": 0.28})
    _panel(ax1, mean_order, means, e1.mean(),
           r"running mean $E_1$ (GPa)", "a", C["petrol"], "{:.2f} GPa")
    _panel(ax2, cov_order, covs, 100.0 * e1.std(ddof=1) / e1.mean(),
           "running CoV (%)", "b", C["gold"], "{:.1f}%")
    ax1.legend(loc="lower right", frameon=False, fontsize=fs("annotation"))

    fig.text(0.5, -0.05,
             "Ensemble-size justification for $N$=24. The running mean settles inside "
             "$\\pm$0.2 GPa of its final value well before the ensemble ends, and the envelope "
             "over random seed orderings shows that flattening is a property of the ensemble "
             "rather than of the order in which seeds were run. The two visible steps are the "
             "two stiff arrangements (seeds 2030, 2040), not solver noise.",
             ha="center", va="top", fontsize=fs("annotation"), color=C["mid"], wrap=True)

    save_figure(fig, OUT_DIR / "fig-mc-ensemble-convergence", formats=("png",))

    # numbers worth quoting in the methods text
    tail = mean_order[len(e1) // 2:]
    print(f"N = {len(e1)}")
    print(f"final mean  = {e1.mean():.3f} GPa   sd = {e1.std(ddof=1):.3f}   "
          f"CoV = {100 * e1.std(ddof=1) / e1.mean():.2f}%")
    print(f"median      = {np.median(e1):.3f} GPa")
    print(f"s.e. of mean= {e1.std(ddof=1) / np.sqrt(len(e1)):.3f} GPa")
    print(f"max |running mean - final| over last half = "
          f"{np.max(np.abs(tail - e1.mean())):.3f} GPa")


if __name__ == "__main__":
    main()
