"""Paper figure F8: what dispersing waviness from tube to tube does to E1.

Rebuilt 2026-10-06 against a proper control. The earlier version compared the dispersed
ensembles with the frozen fixed-waviness ensemble and printed a p-value per level. Those two
designs differ in three things at once (waviness spread, wave-count mix, seed set), so the
"shift against baseline" was not a single-cause number, and its second panel illustrated
Jensen with a spread far wider than any that was solved.

(a) Every level on ONE design: wave counts drawn from (2, 3, 4), seeds 3101-3112, and only the
    waviness CoV changing. CoV = 0 is the control (results/rve_fft_cov_control.json). The
    frozen three-wave ensemble is drawn as a band for reference, and the gap between that
    band and the control is the effect of mixing wave counts alone.
(b) The shift of the mean against the control, with its standard error, beside what Jensen's
    inequality predicts for independent tubes: the frozen E1(w) curve averaged over the
    spread in w, no fitting. Sign and growth agree; the size does not have to, because tubes
    in a cell are not independent.

Data, all at w = 0.20, target V_f = 0.07, 40 voxels a side, Willot:
  results/rve_fft_cov_control.json           CoV 0, the control
  results/rve_fft_waviness_dispersion.json   CoV 0.30
  results/rve_fft_cov_sweep.json             CoV 0.15, 0.45, 0.60
  results/rve_fft_mc_ensemble.json           the frozen three-wave ensemble, reference only

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig09_dispersion
Output: figures/out/F09-dispersion.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import special, stats
from scipy.interpolate import PchipInterpolator

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel, save_figure

OUT_DIR = Path(__file__).parents[2] / "figures" / "out"
R = Path(__file__).parents[2] / "results"

# The frozen knockdown curve, RESULTS-FROZEN Section 3 (three waves per tube).
W_KNOCK = np.array([0.0, 0.1, 0.2, 0.3])
E1_KNOCK = np.array([73.93, 34.40, 13.47, 7.90])
W_NOMINAL = 0.20
N_CONTROL = 12


def load() -> dict[float, np.ndarray]:
    """E1 samples keyed by waviness_cov. Key 0.0 is the FROZEN three-wave ensemble."""
    out: dict[float, np.ndarray] = {}
    base = json.loads((R / "rve_fft_mc_ensemble.json").read_text())
    out[0.00] = np.array([r["e1"] for r in base["realizations"]], dtype=float)

    disp = json.loads((R / "rve_fft_waviness_dispersion.json").read_text())
    out[float(disp["meta"]["waviness_cov"])] = np.array(
        [r["e1"] for r in disp["realizations"]], dtype=float)

    rows = json.loads((R / "rve_fft_cov_sweep.json").read_text())["realizations"]
    for cov in sorted({r["waviness_cov"] for r in rows}):
        out[float(cov)] = np.array(
            [r["e1"] for r in rows if r["waviness_cov"] == cov], dtype=float)
    return dict(sorted(out.items()))


def load_control() -> np.ndarray:
    """E1 at CoV = 0 on the dispersed design (mixed wave counts, the dispersed seeds)."""
    path = R / "rve_fft_cov_control.json"
    if not path.exists():
        raise SystemExit(f"{path.name} missing: run src.fe_rve.spike_fft_cov_control")
    e1 = np.array([r["e1"] for r in json.loads(path.read_text())["realizations"]], dtype=float)
    if e1.size < N_CONTROL:
        raise SystemExit(f"control has {e1.size} of {N_CONTROL} solves; let it finish")
    return e1


def arc_length(w: np.ndarray) -> np.ndarray:
    """Length of a sinusoidal centreline per unit of axial length, for waviness w = a / lambda."""
    k2 = (2.0 * np.pi * np.asarray(w, dtype=float)) ** 2
    return 2.0 / np.pi * np.sqrt(1.0 + k2) * special.ellipe(k2 / (1.0 + k2))


def jensen_shift(cov: np.ndarray) -> np.ndarray:
    """Shift in mean E1 for INDEPENDENT tubes whose w ~ N(w0, (cov w0)^2), clamped at zero.

    The frozen E1(w) curve is interpolated in log E1 (PCHIP) and averaged over the spread,
    each tube weighted by its LENGTH. A straight tube is shorter than a wavy one across
    the same cell, so it holds less of the tube volume, and the rule of mixtures on the
    tube modulus weights by volume. Weighting by number instead, as this function did
    until 2026-10-08, overstates the shift by about half (0.72, 2.76, 5.67, 8.70 GPa at
    CoV 0.15 to 0.60, against 0.52, 1.90, 3.78, 5.71). No parameter is fitted.
    """
    log_e1 = PchipInterpolator(W_KNOCK, np.log(E1_KNOCK), extrapolate=True)
    z = np.linspace(-6.0, 6.0, 4001)
    pdf = stats.norm.pdf(z)
    out = []
    for c in np.atleast_1d(cov):
        w = np.clip(W_NOMINAL * (1.0 + c * z), 0.0, W_KNOCK[-1] * 1.5)
        weight = arc_length(w) * pdf
        out.append(np.trapezoid(np.exp(log_e1(w)) * weight, z) / np.trapezoid(weight, z))
    return np.array(out) - float(np.exp(log_e1(W_NOMINAL)))


def _panel_levels(ax, levels: dict[float, np.ndarray], frozen: np.ndarray) -> None:
    fm, fsd = frozen.mean(), frozen.std(ddof=1)
    ax.axhspan(fm - fsd, fm + fsd, color=C["steel_300"], lw=0, zorder=0)
    ax.axhline(fm, color=C["sub"], ls="--", lw=0.8, zorder=1)
    ax.text(0.64, fm - fsd - 0.35, "three waves per tube, $N = 24$", ha="right", va="top",
            fontsize=fs("annotation"), color=C["sub"])

    covs = np.array(sorted(levels))
    rng = np.random.default_rng(7)
    for cov in covs:
        v = levels[cov]
        ax.plot(cov + rng.uniform(-0.012, 0.012, v.size), v, "o", color=C["cat_blue"], alpha=0.55,
                markersize=2.6, markeredgewidth=0, zorder=2)
    means = np.array([levels[c].mean() for c in covs])
    sds = np.array([levels[c].std(ddof=1) for c in covs])
    ax.errorbar(covs, means, yerr=sds, color=C["cat_black"], marker="o", markersize=4.5, lw=1.2,
                capsize=2.5, zorder=4, label="mixed wave counts, mean ± s.d.")
    ax.plot([covs[0]], [means[0]], "o", color=C["cat_red"], markersize=4.5, zorder=5)
    ax.annotate("control", xy=(covs[0], means[0]), xytext=(0.035, means[0] + 4.0),
                fontsize=fs("annotation"), color=C["cat_red"], ha="left",
                arrowprops=dict(arrowstyle="-", color=C["cat_red"], lw=0.6, shrinkA=1, shrinkB=3))
    ax.set_xlabel("per-tube waviness CoV")
    ax.set_ylabel("$E_1$ (GPa)")
    ax.set_xlim(-0.04, 0.66)
    ax.legend(loc="upper left", frameon=False, fontsize=fs("legend"))


def _panel_shift(ax, levels: dict[float, np.ndarray]) -> None:
    control = levels[0.0]
    covs = np.array([c for c in sorted(levels) if c > 0])
    shift = np.array([levels[c].mean() - control.mean() for c in covs])
    se = np.array([np.sqrt(levels[c].var(ddof=1) / levels[c].size
                           + control.var(ddof=1) / control.size) for c in covs])
    xs = np.linspace(0.0, 0.64, 120)
    ax.plot(xs, jensen_shift(xs), color=C["cat_blue"], ls="--", lw=1.0,
            label="independent tubes, Eq. (7)")
    ax.errorbar(covs, shift, yerr=se, color=C["cat_black"], marker="o", markersize=4.5, lw=0,
                elinewidth=1.0, capsize=2.5, zorder=4, label="solved, mean ± s.e.")
    ax.axhline(0.0, color=C["rule"], lw=0.6)
    ax.set_xlabel("per-tube waviness CoV")
    ax.set_ylabel("shift of mean $E_1$ from control (GPa)")
    ax.set_xlim(-0.04, 0.66)
    ax.legend(loc="upper left", frameon=False, fontsize=fs("legend"))

    pred = jensen_shift(covs)
    for c, s, e, p in zip(covs, shift, se, pred, strict=True):
        print(f"CoV {c:.2f}: shift {s:+.2f} +- {e:.2f} GPa   independent-tube prediction {p:+.2f}")
    for name, x in (("CoV", covs), ("CoV^2", covs ** 2)):
        fit = stats.linregress(np.concatenate([[0.0], x]), np.concatenate([[0.0], shift]))
        print(f"shift against {name:6s}: slope {fit.slope:.2f}  r2 {fit.rvalue ** 2:.3f}")


def main() -> None:
    data = load()
    frozen = data.pop(0.0)
    levels = {0.0: load_control(), **data}
    c = levels[0.0]
    print(f"control (CoV 0, mixed waves): {c.mean():.3f} +- {c.std(ddof=1):.3f} GPa, n = {c.size}")
    print(f"frozen  (three waves)       : {frozen.mean():.3f} +- {frozen.std(ddof=1):.3f} GPa, "
          f"n = {frozen.size}")
    t = stats.ttest_ind(c, frozen, equal_var=False)
    print(f"wave-count mix alone: {c.mean() - frozen.mean():+.2f} GPa, Welch p = {t.pvalue:.3f}")

    apply_style(**PEJ_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 2.9),
                                   gridspec_kw={"wspace": 0.30})
    _panel_levels(ax1, levels, frozen)
    _panel_shift(ax2, levels)
    label_panel(ax1, "a", title="Dispersion on one design")
    label_panel(ax2, "b", title="Shift of the mean")
    save_figure(fig, OUT_DIR / "F09-dispersion", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
