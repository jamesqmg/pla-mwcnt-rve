"""Figures redrawn for the ICMEM completion round. No solving.

The plotted values of this round are read from the tables of docs/results-icmem2.md , so a figure cannot drift from the numbers file. Two
panels still read result files directly: 3(a), checked against 10.2 first, and 3(b), the earlier
solver check of sections 2 and 8. Nothing outside figures/out is written.

Run:  PYTHONPATH=. python -m src.fe_rve.generate_fig_icmem2
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import matplotlib
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel, save_figure
from src.fe_rve import paper_fig04_waviness as f04
from src.fe_rve import paper_fig08_ensemble as f08
from src.fe_rve.generate_fig_solver_check import DOMAIN, fit, law, load

ROOT = Path(__file__).parents[2]
FROZEN = ROOT / "docs" / "results-icmem2.md"
RES = ROOT / "results"
OUT = ROOT / "figures" / "out"
SCRATCH = ROOT / "cache"
E_M = 3.023
PRINT_W = 5.8  # inches; every figure drawn here is placed at the width it is drawn
MESH_BAND, MESH_LIMIT = (10.3, 12.5), 12.39  # the results record 10.2


def rows(family: str) -> list[dict]:
    return json.loads((RES / f"rve_icmem2_{family}.json").read_text())["rows"]


def table(section: str, index: int = 0) -> list[list[str]]:
    """Body rows of the index-th markdown table under "### <section> " in the results record."""
    text = FROZEN.read_text()
    start = text.index(f"### {section} ")
    body = text[start:text.find("\n### ", start + 5)]
    blocks = re.findall(r"(?:^\|.*\|\n)+", body, flags=re.M)
    lines = blocks[index].strip().split("\n")[2:]  # drop the header and the rule
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines]


def check_against_frozen() -> None:
    mesh = {r["n"]: r["e1"] for r in rows("mesh_base")}
    for n, e1 in zip((24, 32, 40, 48, 64, 80), table("10.2")[0][1:]):
        assert abs(mesh[n] - float(e1)) < 0.006, n


def mesh_and_solvers() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PRINT_W, 1.95), gridspec_kw={"wspace": 0.28})
    series = {r["n"]: r["e1"] for r in rows("mesh_base")}
    n = np.array(sorted(series), dtype=float)
    h, e1 = DOMAIN / n, np.array([series[int(v)] for v in n])
    hh = np.linspace(0.0, 0.55, 200)
    ax1.axhspan(*MESH_BAND, color=C["steel_300"], lw=0, label="band 10.3 to 12.5 GPa")
    for order, ls in ((1, "--"), (2, ":")):
        for last, colour in ((slice(None), C["cat_blue"]), (slice(-3, None), C["cat_red"])):
            c1, c0 = np.polyfit(h[last] ** order, e1[last], 1)
            ax1.plot(hh, c0 + c1 * hh**order, ls, color=colour, lw=0.8,
                     label=f"order {order}, {'all grids' if last == slice(None) else 'finest three'}")
    popt = curve_fit(law, h, e1, p0=[12.0, 20.0, 1.8], maxfev=40000)[0]
    assert abs(popt[0] - MESH_LIMIT) < 0.03, popt
    ax1.plot(hh, law(hh, *popt), color=C["cat_black"], lw=1.0, label=f"free order: {popt[0]:.2f} GPa")
    ax1.plot(h, e1, "o", color=C["cat_black"], ms=4)
    ax1.set_xlim(0, 0.55)
    ax1.set_ylim(9.5, 22)
    ax1.set_ylabel(r"axial modulus $E_1$ (GPa)")
    ax1.legend(loc="upper left", frameon=False, fontsize=fs("annotation"), handlelength=1.8)
    label_panel(ax1, "a", title="Mesh series and fits")

    data = load()  # the earlier cell: no end-face copies (the results record 8)
    style = {"ours": ("spectral", C["cat_black"], "o"), "fft": ("hex. voxel FFT", C["cat_blue"], "s"),
             "xfem": ("XFEM", C["cat_red"], "^")}
    for key, (name, colour, marker) in style.items():
        e_inf, _, p = fit(data[key])
        m = np.array(sorted(data[key]), dtype=float)
        y = np.array([data[key][int(v)] for v in m])
        pp = curve_fit(law, DOMAIN / m, y, p0=[e_inf, 100.0, p], maxfev=40000)[0]
        ax2.plot(hh, law(hh, *pp), color=colour, lw=0.8, ls=":")
        ax2.plot(DOMAIN / m, y, color=colour, marker=marker, ms=4, lw=0, label=f"{name}: {e_inf:.1f} GPa")
    m = np.array(sorted(data["fe"]), dtype=float)
    ax2.plot(DOMAIN / m, [data["fe"][int(v)] for v in m], color=C["rule"], marker="x", ms=4, lw=0.8,
             ls="--", label="tetrahedral voxel FE")
    ax2.set_xlim(0, 0.55)
    ax2.set_ylim(11, 28)
    ax2.legend(loc="upper left", frameon=False, fontsize=fs("annotation"))
    label_panel(ax2, "b", title="Other discretisations, earlier cell")
    for ax in (ax1, ax2):
        ax.set_xlabel(r"voxel edge $h$ (tube diameters)")
    save_figure(fig, OUT / "F03-mesh-solvers", formats=("png", "pdf"))


def waviness() -> None:
    w = np.array([float(r[0]) for r in table("10.3")])
    knock = np.array([float(r[3]) for r in table("10.3")])
    e_tube = np.array([float(r[2]) for r in table("10.15", 0)])
    folded = np.array([int(r[4]) > 0 for r in table("10.3")])

    tmp = []
    for value in w:
        path = SCRATCH / f"_icmem2_w{value}.png"
        f04._render_atomistic_w(float(value), path)
        tmp.append(path)

    fig = plt.figure(figsize=(PRINT_W * 0.9, 2.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.74, 1.0], hspace=0.26,
                             bottom=0.11, top=0.95, left=0.09, right=0.985)
    top = outer[0].subgridspec(1, 4, wspace=0.10)
    bottom = outer[1].subgridspec(1, 2, wspace=0.30)
    for i, (value, png) in enumerate(zip(w, tmp, strict=True)):
        ax = fig.add_subplot(top[0, i])
        ax.imshow(mpimg.imread(png))
        ax.set_axis_off()
        label_panel(ax, "abcd"[i], title=f"$w = {value:g}$")

    def ours(ax, y, label=None) -> None:
        ax.plot(w, y, color=C["cat_black"], lw=1.2)
        ax.plot(w[~folded], y[~folded], "o", color=C["cat_black"], ms=4.5, label=label)
        ax.plot(w[folded], y[folded], "o", color=C["cat_black"], ms=4.5, mfc="white", label="folded tubes")

    ax1 = fig.add_subplot(bottom[0, 0])
    ours(ax1, knock, r"this work, $\lambda/d = 4$")
    ax1.plot(f04.BRADSHAW_W, f04.BRADSHAW_RETENTION, "s", color=C["cat_blue"], ms=6, mfc="none",
             mew=1.1, label="Bradshaw et al.,\n" r"$\lambda/d = 100$")
    ax1.set_ylabel(r"retention of $E_1$")
    ax1.set_ylim(0, 1.06)
    ax1.legend(loc="upper right", frameon=False, fontsize=fs("legend"))
    label_panel(ax1, "e", title="Against a solid-tube model")

    ax2 = fig.add_subplot(bottom[0, 1])
    ours(ax2, e_tube)
    ax2.plot(f04.STEIN_W, f04.STEIN_E_CNT, "D", color=C["cat_red"], ms=5.5, mfc="none", mew=1.1)
    ax2.text(0.125, 800, "this work,\nsolid isotropic tube", fontsize=fs("legend"), va="center")
    ax2.text(0.125, 24, "Stein and Wardle,\nshear-compliant tube", fontsize=fs("legend"),
             color=C["cat_red"], va="center")
    ax2.set_yscale("log")
    ax2.set_ylim(2, 3000)
    ax2.set_yticks((10, 100, 1000), labels=("10", "100", "1000"))
    ax2.set_ylabel("effective tube modulus (GPa)")
    label_panel(ax2, "f", title="Against a shear-compliant model")
    for ax in (ax1, ax2):
        ax.set_xlabel(r"waviness $w = a/\lambda$")
    fig.savefig(OUT / "F04-waviness.png", dpi=600)
    plt.close(fig)
    for path in tmp:
        path.unlink()


AFFECTED = {(100, 0.1)}   # the results record 10.7: that cell's tubes interpenetrate; withdrawn, not plotted


def wavelength() -> None:
    one = [(int(r[0]), float(r[1]), float(r[3])) for r in table("10.15", 4)  # lambda/d, w, retention
           if (int(r[0]), float(r[1])) not in AFFECTED]
    fig, ax = plt.subplots(figsize=(PRINT_W * 0.8, 1.75))
    for w, colour, marker in ((0.1, C["cat_blue"], "s"), (0.2, C["cat_black"], "o")):
        cells = [(lod, ret) for lod, value, ret in one if value == w]
        lods = sorted({lod for lod, _ in cells})
        means = [r for r in table("10.7") if float(r[1]) == w and (int(r[0]), w) not in AFFECTED]
        ax.plot(lods, [float(r[4]) for r in means], color=colour, lw=0.9)
        ax.plot(*zip(*cells), marker, color=colour, ls="none", ms=4, label=f"$w = {w:g}$, one-wavelength cells")
        assert lods == [int(r[0]) for r in means]
    for r in table("10.5"):
        ax.plot(float(r[1]), float(r[3]), "^", color=C["cat_black"], ms=5,
                mfc="white" if r[4] == "yes" else C["rule"])
    ax.plot([], [], "^", color=C["cat_black"], mfc=C["rule"], ms=5, label="$w = 0.2$, cubes and 8d to 16d cells")
    ax.plot([], [], "^", color=C["cat_black"], mfc="white", ms=5, label="the same, folded tubes")
    ax.plot([100, 100], [0.37, 0.10], "D", color=C["cat_red"], mfc="none", ms=6, mew=1.1,
            label="Bradshaw et al. ($w$ = 0.1 above, 0.2 below)")
    ax.set_xscale("log")
    ax.set_xticks((3, 4, 8, 12, 25, 50, 100), labels=("3", "4", "8", "12", "25", "50", "100"))
    ax.minorticks_off()
    ax.set_ylim(0, 0.9)
    ax.set_xlabel(r"wavelength over diameter $\lambda/d$")
    ax.set_ylabel(r"retention of $E_1$")
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=fs("annotation"), handlelength=1.2,
              columnspacing=1.0)
    save_figure(fig, OUT / "F10-wavelength", formats=("png", "pdf"))


def modulus_map() -> None:
    e1_rows, et_rows = table("10.6"), table("10.15", 1)
    ws = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
    folded = ws > 0.203  # 10.4
    colours = plt.get_cmap("turbo")(np.linspace(0.05, 0.93, len(e1_rows)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PRINT_W, 2.0), gridspec_kw={"wspace": 0.28})
    for e1_row, et_row, colour, marker in zip(e1_rows, et_rows, colours, "osD^v<>", strict=True):
        assert e1_row[0] == et_row[0]
        e1 = np.array([float(c.rstrip("*")) for c in e1_row[1:]])
        e_t = np.array([float(c) for c in et_row[1:]])
        for ax, y in ((ax1, e1 / e1[0]), (ax2, e_t)):
            ax.plot(ws, y, color=colour, lw=1.0)
            ax.plot(ws[~folded], y[~folded], marker, color=colour, ms=4, label=e1_row[0])
            ax.plot(ws[folded], y[folded], marker, color=colour, ms=4, mfc="white")
    for ax in (ax1, ax2):
        ax.set_yscale("log")
        ax.set_xlabel(r"waviness $w = a/\lambda$")
        ax.minorticks_off()
    ax1.set_ylim(0.045, 1.2)
    ax1.set_yticks((0.1, 0.2, 0.5, 1), labels=("0.1", "0.2", "0.5", "1"))
    ax2.set_yticks((100, 200, 500, 1000), labels=("100", "200", "500", "1000"))
    ax1.set_ylabel(r"retention $E_1(w)\,/\,E_1(0)$")
    ax2.set_ylabel(r"effective tube modulus $E_t$ (GPa)")
    ax1.legend(title=r"target $V_f$", ncol=2, loc="lower left", frameon=False, fontsize=fs("annotation"))
    label_panel(ax1, "a", title="Retention")
    label_panel(ax2, "b", title="Tube modulus, matrix removed")
    save_figure(fig, OUT / "F06-modulus-map", formats=("png", "pdf"))


def ensemble() -> None:
    e1 = np.array([float(r[1]) for r in table("10.15", 3)])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(PRINT_W * 0.9, 1.9), gridspec_kw={"wspace": 0.30})
    f08._panel_distribution(ax1, e1)
    f08._panel_running_mean(ax2, e1)
    label_panel(ax1, "a", title="Distribution over arrangements")
    label_panel(ax2, "b", title="Convergence of the mean")
    save_figure(fig, OUT / "F08-ensemble", formats=("png", "pdf"))


def method() -> None:
    """Fig. 1 drawn at the width it is printed (PRINT_W), text 7 pt or larger: (a) the method flow, (b) waviness,
    (c) to (e) the schematic cell, voxel mesh and spectral grid. "spread of w" for "dispersion of w"."""
    from src.fe_rve import paper_fig01_geometry as f01  # pulls in pyvista, so only when needed

    # shorter wording so every line fits its box at 7 pt; "voxel FE" as panel (d) calls it
    swap = {"ranked spread": "spread by source", "dispersion of $w$": "spread of $w$",
            "periodic cell, $L = 12d$": "cell, $L = 12d$", "voxel finite elements": "voxel FE",
            "against measurement": "vs. measurement"}
    f01.FLOW_STAGES = tuple((head, tuple(swap.get(t, t) for t in lines), fill, edge)
                            for head, lines, fill, edge in f01.FLOW_STAGES)
    rng = np.random.default_rng(f01.SEED)
    geom = f01.generate_continuous_fiber_geometry(f01.TARGET_VF, f01.DOMAIN, rng, radius=f01.RADIUS, axis=f01.AXIS)
    mesh = f01.build_background_mesh(f01.DOMAIN, f01.N_TET)
    tags = f01.classify_continuous_fiber_phase(mesh, geom, interphase_thickness=0.0)
    pngs = [SCRATCH / f"_f1p_{k}.png" for k in ("geo", "tet", "vox")]
    f01._render_geometry(pngs[0])
    f01._render_tet(mesh, tags, pngs[1])
    f01._render_voxel(geom.fiber_centers, pngs[2])

    apply_style(serif=True, box=True, axis_scale=0.82, inside_scale=1.0)   # flow lines 7 pt, heads 9 pt
    fig = plt.figure(figsize=(PRINT_W, 2.55))
    rows = fig.add_gridspec(2, 1, height_ratios=(0.62, 1.0), hspace=0.24, left=0.005, right=0.995, top=0.93, bottom=0.01)
    flow = fig.add_subplot(rows[0])
    f01._draw_method_flow(flow)
    label_panel(flow, "a", title="Method")
    grid = rows[1].subgridspec(1, 4, wspace=0.08, width_ratios=(0.9, 1, 1, 1))
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    f01._draw_waviness_definition(axes[0])
    label_panel(axes[0], "b", title="Waviness")
    titles = ("Tubes in PLA", f"Voxel FE, {f01.N_TET}$^3$", f"FFT grid, {f01.N_VOX}$^3$")
    for ax, png, letter, title in zip(axes[1:], pngs, "cde", titles, strict=True):
        ax.imshow(mpimg.imread(png))
        ax.set_axis_off()
        ax.set_anchor("N")
        label_panel(ax, letter, title=title)
    fig.savefig(OUT / "F01-method.png", dpi=600)
    plt.close(fig)
    for png in pngs:
        png.unlink()
    apply_style(**PEJ_STYLE)


def stress_pair() -> None:
    """Fig. 7 at print size. (a) is re-rendered from the cached field of the paper's stress figure (no solve), its
    bar drawn here; (b) is the morphoGen render with its own bar cut off and redrawn here: turbo, 0 to 6.38 GPa,
    the top read from the original's tick marks (164.7 px per GPa over a 1050 px bar), accurate to about 0.01."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from src.fe_rve.paper_fig06_stress_field import _trim
    from src.fe_rve.render_wavy_stress_atomistic import PAPER_BANDS
    from src.fe_rve.render_wavy_stress_atomistic import main as render

    scene = SCRATCH / "_f05_scene.png"
    vmax_a = render(paper=True, scalar_bar=False, out=scene)
    left = _trim(mpimg.imread(scene))
    scene.unlink()
    right = mpimg.imread(ROOT / "figures" / "out" / "fig-morphogen-stress-surface.png")
    right = _trim(right[:, : int(0.885 * right.shape[1])])     # its bar sits from 0.90 of the width
    vmax_b = 1050 / 164.67

    width, bar_block, gap, title_h = 4.9, 0.50, 0.12, 0.2
    aspects = [im.shape[1] / im.shape[0] for im in (left, right)]
    h = (width - 2 * bar_block - gap) / sum(aspects)
    fig = plt.figure(figsize=(width, h + title_h))
    x = 0.0
    bars = ((vmax_a, PAPER_BANDS, [*range(int(vmax_a) + 1), vmax_a]), (vmax_b, None, list(range(int(vmax_b) + 1))))
    for im, aspect, letter, title, (vmax, bands, ticks) in zip(
            (left, right), aspects, "ab", ("Spectral solver, this work", "Hexahedral FFT, morphoGen"), bars):
        w = aspect * h
        ax = fig.add_axes((x / width, 0, w / width, h / (h + title_h)))
        ax.imshow(im)
        ax.set_axis_off()
        ax.set_title(rf"$\mathbf{{({letter})}}$ {title}", loc="left", fontsize=8)
        cmap = matplotlib.colormaps["turbo"].resampled(bands) if bands else matplotlib.colormaps["turbo"]
        cax = fig.add_axes(((x + w + 0.04) / width, 0.18 * h / (h + title_h), 0.07 / width, 0.64 * h / (h + title_h)))
        bar = fig.colorbar(ScalarMappable(Normalize(0.0, vmax), cmap), cax=cax, ticks=ticks)
        if bands:
            bar.ax.set_yticklabels([*(str(v) for v in range(int(vmax) + 1)), f"{vmax:.1f}"])
        bar.set_label("von Mises (GPa)", fontsize=7)
        bar.ax.tick_params(labelsize=7, direction="in", length=2)
        bar.ax.minorticks_off()
        x += w + bar_block + gap
    fig.savefig(OUT / "F05-stress-pair.png", dpi=500)
    plt.close(fig)
    print(f"stress pair: bars 0 to {vmax_a:.2f} and 0 to {vmax_b:.2f} GPa")


def cell_size() -> None:
    """Fig. 10 drawn at 5.0 in, the width it is printed, so its 7 pt text stays 7 pt."""
    from src.fe_rve import generate_fig_slab_check as slab

    slab.PAGE_FULL_W = 5.0
    save = slab.save_figure

    def tidy(fig, out, **kw):              # legend off the lines, x label inside the figure
        ax = fig.axes[2]
        ax.legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.4, borderaxespad=0.2)
        ax.set_xlabel("voxels a side")
        ax.set_ylim(top=18.4)              # head room: the legend sits above the stiffest cell
        save(fig, out, **kw)

    slab.save_figure = tidy
    slab.main(out=OUT / "F08-cell-size", count_label="tubes across the slab",
              titles=("Cell size", "Scatter between cells", "Stiffest cells, finer grid"), height=2.0)
    apply_style(**PEJ_STYLE)


def mesh_points() -> None:
    """Retention against voxel size away from the baseline (A2), drawn at print size."""
    grids = (24, 32, 40, 48, 64, 80)
    series = {r[0]: r[1:] for r in table("10.15", 5)}
    limits = {r[0]: r for r in table("10.11", 1)}  # columns 7 and 8: retention, retention band
    styles = (("0.1, 4", r"$w$ = 0.1, $\lambda/d$ = 4", "cat_blue", "o"),
              ("0.2, 3 (folded)", r"$w$ = 0.2, $\lambda/d$ = 3", "cat_orange", "^"),
              ("0.2, 4, seed 2026", r"$w$ = 0.2, $\lambda/d$ = 4", "cat_black", "s"),
              ("0.3, 4 (folded)", r"$w$ = 0.3, $\lambda/d$ = 4", "cat_red", "D"),
              ("0.2, 12", r"$w$ = 0.2, $\lambda/d$ = 12", "cat_green", "v"))

    def points(key: str) -> tuple[list[float], list[float]]:
        pairs = [(1 / n, float(v)) for n, v in zip(grids, series[key], strict=True) if v != "-"]
        return [p[0] for p in pairs], [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(PRINT_W * 0.8, 1.9))
    for key, label, colour, marker in styles:
        face = "white" if "folded" in key else C[colour]
        ax.plot(*points(key), color=C[colour], marker=marker, mfc=face, ms=4, lw=0.9, label=label)
        mid = float(limits[key][7])
        low, high = (float(v) for v in limits[key][8].split(" to "))
        ax.errorbar(0, mid, yerr=[[mid - low], [high - mid]], color=C[colour], marker=marker, mfc=face,
                    ms=4, capsize=2.5, lw=0.9)
    for i, seed in enumerate((2027, 2028, 2029)):
        ax.plot(*points(f"0.2, 4, seed {seed}"), color=C["cat_black"], lw=0.6, ls=":",
                label="three more arrangements" if i == 0 else None)
    ax.set_xlim(-0.002, 0.043)
    ax.set_ylim(0, 0.62)
    ax.set_xlabel(r"mesh spacing $h = 1/n$")
    ax.set_ylabel(r"retention of $E_1$")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=fs("annotation"),
              title="open: folded", title_fontsize=fs("annotation"))
    save_figure(fig, OUT / "F04-mesh-points", formats=("png", "pdf"))


def spread() -> None:
    """E1 of the baseline under each choice; every number typed from the results record."""
    # (label, low, high, marked value, colour)
    items = (
        ("cut-voxel rule, 40 voxels", 4.79, 14.67, None, C["cat_red"]),       # 10.8
        ("cut-voxel rule, 64 voxels", 6.71, 13.35, None, C["cat_red"]),       # 10.8
        ("mesh limit and its band", 10.3, 12.5, 12.39, C["cat_blue"]),        # 10.2
        ("40 voxels against the limit", 12.39, 14.67, None, C["cat_blue"]),   # 10.2
        ("2 or 4 sample points, 24-cell mean", 13.86, 15.02, None, C["cat_blue"]),  # 10.1
        ("one cell: mean and s.d.", 14.02, 16.02, 15.02, C["cat_black"]),     # 10.1, 15.02 +- 1.00
        ("24-cell mean: 95% interval", 14.60, 15.45, 15.02, C["cat_black"]),  # 10.1
    )
    fig, ax = plt.subplots(figsize=(PRINT_W * 0.8, 1.6))
    for y, (_, low, high, mark, colour) in enumerate(items):
        ax.plot([low, high], [y, y], color=colour, lw=4, solid_capstyle="butt")
        if mark:
            ax.plot(mark, y, "|", color="white", ms=7, mew=1.4)
        ax.text(high + 0.25, y, f"{low:g} to {high:g}", va="center", fontsize=fs("annotation"))
    ax.set_yticks(range(len(items)), labels=[i[0] for i in items])
    ax.tick_params(axis="y", which="both", length=0)
    ax.set_ylim(len(items) - 0.4, -0.6)
    ax.set_xlim(3, 20)
    ax.set_xlabel(r"axial modulus $E_1$ at $w = 0.2$, $\lambda/d = 4$ (GPa)")
    save_figure(fig, OUT / "F08-spread", formats=("png", "pdf"))


def main() -> None:
    check_against_frozen()
    SCRATCH.mkdir(parents=True, exist_ok=True)   # intermediate renders
    method()  # sets its own style, so before apply_style
    # stress_pair(): panel (b) is a morphoGen render, not redistributed
    cell_size()
    apply_style(**PEJ_STYLE)
    plt.rcParams["savefig.dpi"] = 400
    OUT.mkdir(parents=True, exist_ok=True)
    mesh_and_solvers()
    mesh_points()
    waviness()
    wavelength()
    modulus_map()
    ensemble()
    spread()


if __name__ == "__main__":
    main()
