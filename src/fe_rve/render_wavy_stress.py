"""First-ever WAVY von Mises stress field, rendered in the fig2-stress-combined
"premier-FE" register (smooth interpolated banded turbo field, black outline,
matplotlib outlined-banded serif colorbar) -- NOT raw voxel cubes.

Anti-blocky trick (same as generate_fig2_multiview): cell_data_to_point_data()
+ interpolate_before_map=True so the field reads smooth on the cut faces, and the
colorbar is composited in matplotlib (outlined, serif) rather than the blocky
PyVista bar. Two views: iso cutaway (hero) + longitudinal face (wavy streaks).

The solve is cached to _wavy_stress_field.npz so re-renders never re-solve.
Run:  PYTHONPATH=. python -m src.fe_rve.render_wavy_stress
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm

from figures.style import C, apply_style, fs, label_panel
from src.uq.rve_fft import homogenize_fft, voxelize_wavy_fibers, von_mises_field
from src.uq.rve_wavy_geometry import (
    fiber_polyline,
    generate_wavy_fiber_geometry,
)

DOMAIN, VF, W, N_WAVES, N_SAMPLES, AXIS = 12.0, 0.10, 0.2, 3, 40, 2
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
MACRO_STRAIN = 0.01  # 1% engineering strain, matches generate_fig2_stress_panel.py convention
N = 56
FIELD_CMAP, N_BANDS, PCTL = "turbo", 12, 98.0
OUT_DIR = Path(__file__).parents[2] / "figures" / "out" / "extra"
SCRATCH = Path(__file__).parents[2] / "cache"
CACHE = SCRATCH / "_wavy_stress_field.npz"


def _solve_field() -> np.ndarray:
    if CACHE.exists():
        d = np.load(CACHE)
        if int(d["n"]) == N and float(d["macro_strain"]) == MACRO_STRAIN:
            return d["vm"]
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    lam, mu, vf = voxelize_wavy_fibers(geom, N, MATRIX, FIBER)
    macro = np.zeros((3, 3))
    macro[AXIS, AXIS] = MACRO_STRAIN
    _, info = homogenize_fft(lam, mu, macro, domain_size=DOMAIN, tol=1e-4,
                             max_iter=8000, scheme="willot", return_field=True)
    vm = von_mises_field(info["stress_field"])
    np.savez(CACHE, vm=vm, n=N, macro_strain=MACRO_STRAIN)
    print(f"solved wavy field: vf={vf:.3f} iters={info['iterations']} "
          f"vm max={vm.max():.0f} mean={vm.mean():.1f}", flush=True)
    return vm


def _stress_colored_tubes(vm: np.ndarray):
    """Smooth wavy fiber tubes colored by the local von Mises stress sampled from
    the FFT field. Regenerates the (deterministic) geometry, builds a spline tube
    per fiber, and interpolates the voxel stress onto the tube surfaces."""
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    grid = pv.ImageData(dimensions=(N + 1,) * 3, spacing=(DOMAIN / N,) * 3)
    grid.cell_data["von_mises_GPa"] = vm.ravel(order="F")
    grid = grid.cell_data_to_point_data()

    sampled = []
    for fib in geom.fibers:
        poly = fiber_polyline(fib, DOMAIN, geom.n_samples)  # (n+1,3) centerline
        tube = pv.Spline(poly, 90).tube(radius=0.5, n_sides=12)
        sampled.append(tube.sample(grid))       # interpolate stress onto tube surface
    merged = sampled[0].merge(sampled[1:]) if len(sampled) > 1 else sampled[0]
    return merged, len(geom.fibers)


def _render_tubes(tubes, vmax: float, view: str, out: Path, window) -> None:
    p = pv.Plotter(off_screen=True, window_size=window)
    p.set_background("white")
    p.add_mesh(tubes, scalars="von_mises_GPa", cmap=FIELD_CMAP, clim=(0.0, vmax),
               n_colors=N_BANDS, interpolate_before_map=True, smooth_shading=False,
               ambient=0.5, diffuse=0.6, specular=0.0, show_scalar_bar=False,
               show_edges=True, edge_color="black", line_width=0.3, edge_opacity=0.35)
    p.add_mesh(pv.Box(bounds=(0, DOMAIN, 0, DOMAIN, 0, DOMAIN)),
               style="wireframe", color="black", line_width=2.0, opacity=0.6)
    p.enable_parallel_projection()
    if view == "iso":
        p.camera_position = "iso"
        p.camera.azimuth = 20
        p.camera.elevation = 14
    else:  # longitudinal: look along y so the wavy tubes read as wavy streaks
        p.view_xz()
    p.reset_camera()
    p.camera.zoom(1.05 if view == "iso" else 1.15)
    p.screenshot(str(out))
    p.close()


def main() -> None:
    vm = _solve_field()
    tubes, nfib = _stress_colored_tubes(vm)
    tvm = tubes["von_mises_GPa"]
    vmax = float(np.percentile(tvm, PCTL))
    print(f"stress-colored tubes: {nfib} fibers, tube-vm p{PCTL:.0f}={vmax:.0f} GPa", flush=True)

    iso_png = SCRATCH / "_wstress_iso.png"
    lon_png = SCRATCH / "_wstress_lon.png"
    _render_tubes(tubes, vmax, "iso", iso_png, window=(1500, 1200))
    _render_tubes(tubes, vmax, "longitudinal", lon_png, window=(1050, 1200))

    apply_style(serif=True, axis_scale=1.3, inside_scale=1.3)
    fig = plt.figure(figsize=(9.0, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.05)
    axlist = []
    for i, (png, title, lab) in enumerate((
        (iso_png, "Stress along the wavy fibers", "a"),
        (lon_png, "Longitudinal view", "b"),
    )):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(mpimg.imread(png))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=fs("title"))
        label_panel(ax, lab)
        axlist.append(ax)

    norm = BoundaryNorm(np.linspace(0.0, vmax, N_BANDS + 1), ncolors=256)
    sm = ScalarMappable(norm=norm, cmap=FIELD_CMAP)
    cbar = fig.colorbar(sm, ax=axlist, fraction=0.045, pad=0.03)
    cbar.set_label("S, von Mises  (GPa)", fontsize=fs("axis_label", "axis"))
    cbar.ax.tick_params(labelsize=fs("tick", "axis"))
    cbar.outline.set_linewidth(1.4)
    cbar.outline.set_edgecolor(C["charcoal"])

    fig.text(0.5, 0.02,
             "Von Mises stress mapped onto the wavy MWCNTs under axial load. Concentrations "
             "recur at the wave crests (maximum curvature), not along the straight runs -- the "
             "mechanism behind the axial-modulus knockdown (Fig. 7). Enabled by the FFT solve; "
             "no converged wavy stress field existed before.",
             ha="center", va="top", fontsize=fs("annotation"), color=C["mid"], wrap=True)

    out = OUT_DIR / "fig-wavy-stress.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote: {out}")
    iso_png.unlink()
    lon_png.unlink()


if __name__ == "__main__":
    main()
