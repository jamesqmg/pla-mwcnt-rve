"""Paper figure F6: axial modulus over volume fraction and waviness, as a contour map.

The print counterpart of the rotating surface in the explorer (build_modulus_surface.py)
and of generate_fig_3d_surface.py. A 3D surface hides its far side and cannot be read
off a page; a filled contour map with labelled iso-lines can.

(a) E1 as a surface over the solved 7 x 7 grid, for the shape (added 2026-10-07).
(b) The same grid as a contour map with labelled iso-lines, for reading values;
    log-spaced levels because E1 spans 5 to 122 GPa.
(c) The same cells as retention E1(w) / E1(0), one line per volume fraction. The lines
    fan out at high waviness: the dilute cells appear to retain more.
(d) The effective tube modulus E_t = (E1 - (1 - V_f) E_m) / V_f at the volume fraction
    each cell achieved. The seven lines collapse onto one curve, so the fan in (c) is the
    matrix share and not an effect of tube spacing (added 2026-10-07).

Contours are drawn straight on the 49 solved cells (linear between them); nothing is
smoothed or extrapolated. Data: results/rve_fft_2dsweep.json (spike_fft_2dsweep.py).

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig07_modulus_map
Output: figures/out/F07-modulus-map.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from figures.style import (
    C, PAGE_FULL_W, PEJ_STYLE, apply_style, field_cmap, fs, label_panel, save_figure,
)

ROOT = Path(__file__).parents[2]
SWEEP = ROOT / "results" / "rve_fft_2dsweep.json"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"

ISO_LEVELS = (7.5, 10, 15, 20, 30, 40, 60, 80, 100)   # GPa, labelled iso-lines
MARKERS = "osD^v<>"   # one per volume fraction
E_MATRIX = 3.023       # GPa, neat PLA, as solved


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Target volume fractions, waviness values, E1[vf, w] and achieved V_f[vf, w]."""
    cells = json.loads(SWEEP.read_text())["cells"]
    vfs = np.array(sorted({c["vf_target"] for c in cells}))
    ws = np.array(sorted({c["w"] for c in cells}))
    e1 = np.full((vfs.size, ws.size), np.nan)
    achieved = np.full_like(e1, np.nan)
    for c in cells:
        ij = np.searchsorted(vfs, c["vf_target"]), np.searchsorted(ws, c["w"])
        e1[ij], achieved[ij] = c["e1"], c["vf"]
    if np.isnan(e1).any():
        raise SystemExit(f"sweep incomplete: {int(np.isnan(e1).sum())} cells missing")
    return vfs, ws, e1, achieved


def _panel_map(fig, ax, vfs: np.ndarray, ws: np.ndarray, e1: np.ndarray) -> None:
    ww, vv = np.meshgrid(ws, vfs)
    norm = LogNorm(vmin=e1.min(), vmax=e1.max())
    filled = ax.contourf(ww, vv, e1, levels=np.geomspace(e1.min(), e1.max(), 25),
                         cmap=field_cmap(), norm=norm)
    line_colours = [C["ink"]] * len(ISO_LEVELS)
    lines = ax.contour(ww, vv, e1, levels=ISO_LEVELS, colors=line_colours, linewidths=0.6)
    ax.clabel(lines, fmt="%g", fontsize=fs("annotation"), inline_spacing=2)
    ax.plot(ww.ravel(), vv.ravel(), "o", color="white", markersize=2.0,
            markeredgecolor=C["ink"], markeredgewidth=0.4)
    cb = fig.colorbar(filled, ax=ax, pad=0.03, ticks=(5, 10, 20, 50, 100), format="%g")
    cb.set_label(r"$E_1$ (GPa)", fontsize=fs("axis_label", "axis"))
    cb.ax.tick_params(labelsize=fs("tick", "axis"), direction="in")
    cb.ax.minorticks_off()
    ax.set_xlabel(r"waviness $w = a/\lambda$")
    ax.set_ylabel(r"volume fraction $V_f$")


def _panel_surface(ax, vfs: np.ndarray, ws: np.ndarray, e1: np.ndarray) -> None:
    ww, vv = np.meshgrid(ws, vfs)
    z = np.log10(e1)
    ax.plot_surface(ww, vv, z, cmap=field_cmap(), edgecolor=C["ink"], linewidth=0.25,
                    rstride=1, cstride=1, antialiased=True, shade=False)
    ax.set_zticks(np.log10((5, 10, 20, 50, 100)), labels=("5", "10", "20", "50", "100"))
    ax.set_xticks((0, 0.1, 0.2, 0.3))
    ax.set_yticks((0.03, 0.06, 0.09, 0.12))
    ax.set_xlabel(r"$w$", labelpad=-8)
    ax.set_ylabel(r"$V_f$", labelpad=-6)
    ax.set_zlabel(r"$E_1$ (GPa)", labelpad=-9)
    ax.tick_params(pad=-3, labelsize=fs("tick", "axis") - 1)
    ax.view_init(elev=24, azim=38)
    ax.set_box_aspect((1, 1, 0.78), zoom=0.92)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(C["rule"])
        axis._axinfo["grid"]["linewidth"] = 0.3


def _panel_lines(ax, vfs: np.ndarray, ws: np.ndarray, y: np.ndarray, *, legend: bool) -> None:
    cmap = field_cmap()
    shade = np.linspace(0.08, 0.92, vfs.size)     # blue = dilute, red = most loaded
    for i, vf in enumerate(vfs):
        ax.plot(ws, y[i], marker=MARKERS[i], color=cmap(shade[i]), lw=1.0, markersize=3.2,
                label=f"{vf:.3f}".rstrip("0"))
    ax.set_yscale("log")
    ax.set_xlabel(r"waviness $w = a/\lambda$")
    if legend:
        ax.legend(title=r"$V_f$", frameon=False, fontsize=fs("annotation"),
                  title_fontsize=fs("annotation"), labelspacing=0.2, handlelength=1.4,
                  loc="lower left", ncols=2, columnspacing=0.9)


def main() -> None:
    vfs, ws, e1, achieved = load()
    ret = e1 / e1[:, :1]
    e_tube = (e1 - (1.0 - achieved) * E_MATRIX) / achieved
    print(f"E1 range {e1.min():.2f} to {e1.max():.2f} GPa over {e1.size} cells")
    for j, w in enumerate(ws):
        col = e_tube[:, j]
        print(f"w = {w:.2f}: retention {ret[:, j].min():.3f} to {ret[:, j].max():.3f}; "
              f"tube modulus {col.mean():6.1f} GPa, CoV {100 * col.std(ddof=1) / col.mean():.1f}%")

    apply_style(**PEJ_STYLE)
    _draw_paper(vfs, ws, ret, e_tube)
    _draw_four_panel(vfs, ws, e1, ret, e_tube)


def _draw_paper(vfs: np.ndarray, ws: np.ndarray, ret: np.ndarray, e_tube: np.ndarray) -> None:
    """A two-panel alternative (retention, and the collapse), tried on 2026-10-09 to save length."""
    fig, (ax_r, ax_t) = plt.subplots(1, 2, figsize=(PAGE_FULL_W, 3.0))
    _panel_lines(ax_r, vfs, ws, ret, legend=True)
    ax_r.set_yticks((0.1, 0.2, 0.5, 1.0), labels=("0.1", "0.2", "0.5", "1"))
    ax_r.set_ylabel(r"retention $E_1(w)\,/\,E_1(0)$")
    _panel_lines(ax_t, vfs, ws, e_tube, legend=False)
    ax_t.set_yticks((100, 200, 500, 1000), labels=("100", "200", "500", "1000"))
    ax_t.set_ylabel(r"effective tube modulus $E_t$ (GPa)")
    label_panel(ax_r, "a", title="Retention")
    label_panel(ax_t, "b", title="Tube modulus, matrix removed")
    save_figure(fig, OUT_DIR / "not-in-paper" / "fig-modulus-map-two-panel", formats=("png", "pdf"))


def _draw_four_panel(vfs: np.ndarray, ws: np.ndarray, e1: np.ndarray, ret: np.ndarray,
                     e_tube: np.ndarray) -> None:
    """The figure in the paper: surface, contour map, retention, and the collapse."""
    fig = plt.figure(figsize=(PAGE_FULL_W, 5.5))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.0), wspace=0.42, hspace=0.42,
                            left=0.09, right=0.96, top=0.95, bottom=0.08)
    ax_s = fig.add_subplot(grid[0, 0], projection="3d")
    ax_m, ax_r, ax_t = (fig.add_subplot(g) for g in (grid[0, 1], grid[1, 0], grid[1, 1]))
    _panel_surface(ax_s, vfs, ws, e1)
    _panel_map(fig, ax_m, vfs, ws, e1)
    _panel_lines(ax_r, vfs, ws, ret, legend=True)
    ax_r.set_yticks((0.1, 0.2, 0.5, 1.0), labels=("0.1", "0.2", "0.5", "1"))
    ax_r.set_ylabel(r"retention $E_1(w)\,/\,E_1(0)$")
    _panel_lines(ax_t, vfs, ws, e_tube, legend=False)
    ax_t.set_yticks((100, 200, 500, 1000), labels=("100", "200", "500", "1000"))
    ax_t.set_ylabel(r"effective tube modulus $E_t$ (GPa)")
    ax_s.text2D(0.0, 1.0, r"$\mathbf{(a)}$ Modulus surface", transform=ax_s.transAxes,
                fontsize=fs("axis_label", "axis"), ha="left", va="bottom")
    label_panel(ax_m, "b", title="Contour map")
    label_panel(ax_r, "c", title="Retention")
    label_panel(ax_t, "d", title="Tube modulus, matrix removed")
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"F07-modulus-map.{ext}")
    plt.close(fig)

if __name__ == "__main__":
    main()
