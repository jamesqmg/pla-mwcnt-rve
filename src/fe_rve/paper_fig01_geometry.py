"""Fig 1 (multiscale geometry) -- FFT/atomistic rebuild (2026-07-19).

Three panels + an atomistic zoom-in, all PyVista off-screen renders composited in
matplotlib (paper track: white bg, library-default 3D colors, serif labels):
  (a) continuum RVE: translucent PLA cell + aligned continuum MWCNT rods (the
      scale the homogenization solve uses) WITH an atomistic MWCNT zoom-in inset
      -- 'each rod is really a multi-wall CNT' (bridges the atomic vs continuum scale).
  (b) tetrahedral phase-tagged mesh (voxel-FE) -- the staircase discretization that
      hit the 330x-contrast wall (motivates the FFT reopen; cf. Fig 5, Sec. 17).
  (c) structured voxel grid -- the discretization the FFT spectral solver uses.

New file; leaves the legacy fig1-geometry-3d.png untouched.
Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig01_geometry
"""
from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pyvista as pv
import skfem
from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel
from src.uq.rve_continuous_geometry import generate_continuous_fiber_geometry
from src.uq.rve_mesh import (
    INCLUSION_PHASE,
    MATRIX_PHASE,
    build_background_mesh,
    classify_continuous_fiber_phase,
)
from src.fe_rve.mwcnt_atomistic import place_mwcnt_cell

DOMAIN, TARGET_VF, RADIUS, AXIS, SEED = 12.0, 0.12, 0.5, 2, 7
N_TET = 32
N_VOX = 20
FIBER_COLOR, BOX_COLOR = "white", "gray"
MATRIX_SOLID = "#C8CCCF"
MATRIX_ELEM, INCLUSION_ELEM = "lightgray", "#3B4CC0"
ATOM, BOND = "#5a616b", "#2f343a"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"
SCRATCH = Path(__file__).parents[2] / "cache"


def _iso(pl):
    pl.camera_position = "iso"
    pl.camera.azimuth = 25
    pl.camera.elevation = 15
    pl.reset_camera()
    pl.camera.zoom(1.05)


GEOM_CENTERS = [(-30, -18), (0, -18), (30, -18), (-30, 18), (0, 18), (30, 18)]


def _render_geometry(out):
    """RVE geometry: aligned atomistic MWCNTs (each rod IS a multi-wall CNT) inside
    a translucent PLA cell (paper track: white bg, graphite atoms)."""
    tubes, bounds = place_mwcnt_cell(GEOM_CENTERS, length=32, waviness=0.0)
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1400))
    pl.enable_depth_peeling()
    box = pv.Box(bounds=bounds)
    pl.add_mesh(box, color=MATRIX_SOLID, opacity=0.10, show_edges=False)
    pl.add_mesh(box, style="wireframe", color=BOX_COLOR, opacity=0.4, line_width=2)
    for pos, bonds in tubes:
        cloud = pv.PolyData(pos)
        sph = cloud.glyph(scale=False, orient=False,
                          geom=pv.Sphere(radius=0.42, theta_resolution=14, phi_resolution=14))
        pl.add_mesh(sph, color=ATOM, specular=0.35, specular_power=15,
                    smooth_shading=True, ambient=0.35, diffuse=0.75)
        lines = np.hstack([np.full((len(bonds), 1), 2), bonds]).ravel()
        pl.add_mesh(pv.PolyData(pos, lines=lines).tube(radius=0.1, n_sides=6), color=BOND)
    pl.add_light(pv.Light(position=(-0.5, 1, 0.8), color="white", intensity=0.5))
    pl.set_background("white")
    _iso(pl)
    pl.screenshot(str(out))
    pl.close()


def _render_tet(mesh: skfem.MeshTet, tags, out):
    pts, conn = mesh.p.T, mesh.t.T
    n = conn.shape[0]
    cells = np.hstack([np.full((n, 1), 4), conn]).astype(np.int64).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(n, pv.CellType.TETRA), pts)
    grid.cell_data["phase"] = tags
    clip = grid.clip_box(bounds=(DOMAIN / 2, DOMAIN, DOMAIN / 2, DOMAIN, 0, DOMAIN), invert=True)
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1400))
    pl.add_mesh(clip, scalars="phase", show_edges=True, edge_color="black", line_width=0.3,
                cmap=[MATRIX_ELEM, INCLUSION_ELEM], clim=(MATRIX_PHASE, INCLUSION_PHASE),
                show_scalar_bar=False)
    pl.add_mesh(pv.Box(bounds=(0, DOMAIN, 0, DOMAIN, 0, DOMAIN)), style="wireframe",
                color=BOX_COLOR, opacity=0.3, line_width=1)
    pl.set_background("white")
    _iso(pl)
    pl.screenshot(str(out))
    pl.close()


def _voxel_phase(centers, n):
    """Binary (n,n,n) fiber tag on a structured grid: voxel is fiber if its
    transverse center lies within RADIUS of any fiber (periodic min-image)."""
    h = DOMAIN / n
    coord = (np.arange(n) + 0.5) * h
    gx, gy, _ = np.meshgrid(coord, coord, coord, indexing="ij")
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=2))) * DOMAIN
    img = (centers[:, None, :] + shifts[None, :, :]).reshape(-1, 2)
    px, py = gx[..., None], gy[..., None]
    d2 = (px - img[:, 0]) ** 2 + (py - img[:, 1]) ** 2
    return (d2.min(-1) <= RADIUS**2).astype(float)


def _render_voxel(centers, out):
    phase = _voxel_phase(centers, N_VOX)
    grid = pv.ImageData(dimensions=(N_VOX + 1,) * 3, spacing=(DOMAIN / N_VOX,) * 3)
    grid.cell_data["phase"] = phase.ravel(order="F")
    clip = grid.clip_box(bounds=(DOMAIN / 2, DOMAIN, DOMAIN / 2, DOMAIN, 0, DOMAIN), invert=True)
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1400))
    pl.add_mesh(clip, scalars="phase", show_edges=True, edge_color="black", line_width=0.4,
                cmap=[MATRIX_ELEM, INCLUSION_ELEM], clim=(0, 1), show_scalar_bar=False)
    pl.add_mesh(pv.Box(bounds=(0, DOMAIN, 0, DOMAIN, 0, DOMAIN)), style="wireframe",
                color=BOX_COLOR, opacity=0.3, line_width=1)
    pl.set_background("white")
    _iso(pl)
    pl.screenshot(str(out))
    pl.close()


def _draw_waviness_definition(ax) -> None:
    """The one geometric constant of the study, drawn: w = a / lambda for a sinusoid."""
    z = np.linspace(0.0, 2.0, 400)
    amp = 0.2                                   # w = 0.2 at unit wavelength, the headline case
    x = amp * np.sin(2 * np.pi * z)
    ax.plot(x, z, color=C["cat_blue"], lw=2.2, solid_capstyle="round")
    ax.plot([0, 0], [-0.05, 2.05], color=C["rule"], lw=0.6, ls=(0, (4, 3)))
    dim = dict(arrowstyle="<->", color=C["dark"], lw=0.7, shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(0.0, 1.25), xytext=(amp, 1.25), arrowprops=dim)
    ax.text(amp + 0.06, 1.25, "$a$", ha="left", va="center",
            fontsize=fs("axis_label", "axis"))
    ax.annotate("", xy=(-0.42, 0.75), xytext=(-0.42, 1.75), arrowprops=dim)
    ax.text(-0.47, 1.25, r"$\lambda$", ha="right", va="center",
            fontsize=fs("axis_label", "axis"))
    for zz in (0.75, 1.75):
        ax.plot([-0.45, -amp], [zz, zz], color=C["mid"], lw=0.5)
    ax.text(0.0, -0.22, r"$w = a/\lambda$", ha="center", va="top",
            fontsize=fs("axis_label", "axis"))
    ax.set_xlim(-0.75, 0.55)
    ax.set_ylim(-0.5, 2.1)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.axis("off")


# Stages of the method, left to right: (heading, lines, fill, edge colour key).
FLOW_STAGES = (
    ("Inputs", ("PLA: $E_m$, $\\nu_m$", "tube: $E_f$, $\\nu_f$", "$w$, $\\lambda/d$, $V_f$"),
     "#ECEFF1", "sub"),
    ("Geometry", ("periodic cell, $L = 12d$", "sinusoidal tubes", "random placement"),
     "#DCE9F8", "cat_blue"),
    ("Spectral solve", ("voxel grid, $n^3$", "six unit strains", "stiffness $\\mathbb{C}^*$"),
     "#DCE9F8", "cat_blue"),
    ("Verification", ("three closed forms", "mesh limit $E_\\infty$", "voxel finite elements"),
     "#DDF1E2", "cat_green"),
    ("Studies", ("$w$, $\\lambda/d$, $V_f$ sweeps", "24 arrangements", "dispersion of $w$"),
     "#FBE0E2", "cat_red"),
    ("Outputs", ("$E_1$, $E_2$, $E_t(w)$", "ranked spread", "against measurement"),
     "#FCEFD2", "cat_orange"),
)


def _draw_method_flow(ax) -> None:
    """The method as one row of stages; the stochastic stage is dashed."""
    n, gap = len(FLOW_STAGES), 0.022
    width = (1.0 - gap * (n - 1)) / n
    for i, (head, lines, fill, edge) in enumerate(FLOW_STAGES):
        x0 = i * (width + gap)
        ax.add_patch(FancyBboxPatch(
            (x0, 0.04), width, 0.92, boxstyle="round,pad=0,rounding_size=0.018",
            facecolor=fill, edgecolor=C[edge], linewidth=0.9,
            linestyle="--" if head == "Studies" else "-"))
        ax.text(x0 + width / 2, 0.80, head, ha="center", va="center", fontweight="bold",
                fontsize=fs("legend"), color=C[edge] if edge != "sub" else C["ink"])
        for k, line in enumerate(lines):
            ax.text(x0 + width / 2, 0.57 - 0.19 * k, line, ha="center", va="center",
                    fontsize=fs("annotation") - 1, color=C["ink"])
        if i < n - 1:
            ax.annotate("", xy=(x0 + width + gap, 0.5), xytext=(x0 + width, 0.5),
                        arrowprops=dict(arrowstyle="-|>", color=C["ink"], lw=0.9,
                                        shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def main() -> None:
    rng = np.random.default_rng(SEED)
    geom = generate_continuous_fiber_geometry(TARGET_VF, DOMAIN, rng, radius=RADIUS, axis=AXIS)
    mesh = build_background_mesh(DOMAIN, N_TET)
    tags = classify_continuous_fiber_phase(mesh, geom, interphase_thickness=0.0)
    print(f"n fibers {len(geom.fiber_centers)}, Vf {geom.achieved_vf:.3f}")

    geo_png = SCRATCH / "_f1_geo.png"
    tet_png = SCRATCH / "_f1_tet.png"
    vox_png = SCRATCH / "_f1_vox.png"
    _render_geometry(geo_png)
    _render_tet(mesh, tags, tet_png)
    _render_voxel(geom.fiber_centers, vox_png)

    apply_style(**PEJ_STYLE)
    fig = plt.figure(figsize=(PAGE_FULL_W, 3.25))
    rows = fig.add_gridspec(2, 1, height_ratios=(0.52, 1.0), hspace=0.22,
                            left=0.01, right=0.99, top=0.94, bottom=0.01)
    flow_ax = fig.add_subplot(rows[0])
    _draw_method_flow(flow_ax)
    label_panel(flow_ax, "a", title="Method")
    grid = rows[1].subgridspec(1, 4, wspace=0.08, width_ratios=(0.9, 1, 1, 1))
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    _draw_waviness_definition(axes[0])
    label_panel(axes[0], "b", title="Waviness")
    titles = ("Nanotubes in PLA", f"Voxel FE, {N_TET}$^3$", f"FFT grid, {N_VOX}$^3$")
    for ax, png, lab, title in zip(axes[1:], (geo_png, tet_png, vox_png), "cde", titles,
                                   strict=True):
        ax.imshow(mpimg.imread(png))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_anchor("N")
        label_panel(ax, lab, title=title)

    fig.savefig(OUT_DIR / "F01-geometry.png", dpi=600)
    plt.close(fig)
    for p in (geo_png, tet_png, vox_png):
        p.unlink()


if __name__ == "__main__":
    main()
