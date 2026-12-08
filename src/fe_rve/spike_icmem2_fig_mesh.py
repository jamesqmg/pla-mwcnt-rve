"""A2 panel: retention against mesh spacing away from the baseline, with the limit and fit band at
h = 0 (rule in spike_icmem2_collect). Open markers: folded tubes. No solving.

    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_fig_mesh
Output: figures/out/F12-mesh-points.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, save_figure
from src.fe_rve.spike_icmem2_collect import RES, retention

ROOT = Path(__file__).parents[2]
SERIES = (  # key, label, colour, marker
    ("w0.1_l4", r"$w$ = 0.1, $\lambda/d$ = 4", "cat_blue", "o"),
    ("base_s2026", r"$w$ = 0.2, $\lambda/d$ = 4 (baseline)", "cat_black", "s"),
    ("w0.2_l3", r"$w$ = 0.2, $\lambda/d$ = 3", "cat_orange", "^"),
    ("w0.3_l4", r"$w$ = 0.3, $\lambda/d$ = 4", "cat_red", "D"),
    ("w0.2_l12", r"$w$ = 0.2, $\lambda/d$ = 12", "cat_green", "v"),
)


def main() -> None:
    summary = json.loads((RES / "rve_icmem2_summary.json").read_text())["mesh_limits"]
    rows = {k: [] for k in summary}
    for r in json.loads((RES / "rve_icmem2_mesh_pts.json").read_text())["rows"]:
        rows[r["point"]].append(r)
    rows["base_s2026"] = json.loads((RES / "rve_icmem2_mesh_base.json").read_text())["rows"]

    apply_style(**PEJ_STYLE)
    fig, ax = plt.subplots(figsize=(PAGE_FULL_W, 3.4))
    for key, label, colour, marker in SERIES:
        face = "white" if summary[key]["n_folded"] else C[colour]
        data = sorted(rows[key], key=lambda r: r["n"])
        ax.plot([1 / r["n"] for r in data], [retention(r) for r in data], color=C[colour],
                marker=marker, markerfacecolor=face, markersize=4.5, lw=1.0, label=label)
        mid, (lo, hi) = summary[key]["retention"], summary[key]["retention_band"]
        ax.errorbar(0, mid, yerr=[[mid - lo], [hi - mid]], color=C[colour], marker=marker,
                    markerfacecolor=face, markersize=4.5, capsize=2.5, lw=0.9)
    # the other three baseline arrangements, thin
    for i, seed in enumerate((2027, 2028, 2029)):
        data = sorted(rows[f"base_s{seed}"], key=lambda r: r["n"])
        ax.plot([1 / r["n"] for r in data], [retention(r) for r in data], color=C["cat_black"],
                lw=0.6, ls=":", label="baseline, three more arrangements" if i == 0 else None)
    ax.set_xlim(-0.002, 0.044)
    ax.set_ylim(0, 0.75)
    ax.set_xlabel(r"mesh spacing $h = 1/n$", fontsize=fs("axis_label"))
    ax.set_ylabel("retention (fraction of straight-tube modulus)", fontsize=fs("axis_label"))
    ax.legend(frameon=False, fontsize=fs("legend"), ncol=2, loc="upper left",
              title="open markers: folded tubes", title_fontsize=fs("legend"))
    save_figure(fig, ROOT / "figures" / "out" / "F12-mesh-points", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
