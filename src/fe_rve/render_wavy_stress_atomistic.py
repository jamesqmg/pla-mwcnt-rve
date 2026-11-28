"""Atomistic wavy MWCNTs coloured by the FFT-converged von Mises stress field.

The existing hero (render_wavy_stress.py) draws each fiber as a smooth spline tube.
This one swaps the smooth tube for the real atomistic lattice -- visible carbon rings --
swept along the SAME solved centerline, with every atom coloured by the local stress.
So it is the same physics and the same geometry, rendered at the scale a reader
actually pictures a nanotube at.

Geometry provenance: identical to render_wavy_stress.py (seed 2026, w=0.2, domain 12,
n_waves=3), so the centerlines here ARE the ones that were solved. Each fiber carries
its own random phase and its own random transverse oscillation plane, which is what
makes the cell read as randomly tangled rather than as a row of matched sine curves.
Nothing is stylised: no multi-frequency or random-walk waviness is added, because none
was solved.

The tube is swept with a rotation-minimising (parallel-transport) frame so the lattice
does not spuriously twist around the centerline as it bends.

Run:  PYTHONPATH=. python -m src.fe_rve.render_wavy_stress_atomistic
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from src.fe_rve.mwcnt_atomistic import CC_MAX, DEFAULT_WALLS
from src.fe_rve.render_wavy_stress import (
    AXIS, DOMAIN, N, N_SAMPLES, N_WAVES, VF, W, _solve_field,
)
from src.uq.rve_wavy_geometry import fiber_polyline, generate_wavy_fiber_geometry

OUT_DIR = Path(__file__).parents[2] / "figures" / "out"
FIBER_RADIUS = 0.5          # domain units, matches the solve
TUBE_REPEATS = 46           # ASE unit cells along the fiber
WALLS = DEFAULT_WALLS       # concentric armchair walls
CMAP = "turbo"
BG = "#0b0d10"
BOX_COLOR = "#c8922a"
# Print variant for the manuscript: white ground, dark annotation, and enough pixels
# to clear the journal's 500 dpi rule for a combination figure at a 6.27 in width.
PAPER_BG, PAPER_INK, PAPER_BOX = "white", "#23242B", "#5B6672"
PAPER_WINDOW = (3200, 2820)
PAPER_BANDS = 12


def _straight_tube() -> tuple[np.ndarray, np.ndarray]:
    """A straight multiwall tube: positions normalised to axial [0,1] and unit radius."""
    from ase.build import nanotube

    pos_list = []
    for (n, m) in WALLS:
        pos_list.append(nanotube(n, m, length=TUBE_REPEATS).get_positions())
    pos = np.concatenate(pos_list, axis=0)

    bonds = cKDTree(pos).query_pairs(CC_MAX, output_type="ndarray")

    z = pos[:, 2]
    z_norm = (z - z.min()) / np.ptp(z)
    xy = pos[:, :2] - pos[:, :2].mean(axis=0)
    xy /= np.abs(xy).max()          # unit transverse extent
    return np.column_stack([xy, z_norm]), bonds


def _frames(curve: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation-minimising frame along a polyline: tangent, normal, binormal."""
    tang = np.gradient(curve, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)

    seed = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(seed, tang[0])) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    nrm = np.empty_like(tang)
    n0 = seed - np.dot(seed, tang[0]) * tang[0]
    nrm[0] = n0 / np.linalg.norm(n0)
    for i in range(1, len(tang)):                      # parallel transport
        v = nrm[i - 1] - np.dot(nrm[i - 1], tang[i]) * tang[i]
        nrm[i] = v / np.linalg.norm(v)
    binorm = np.cross(tang, nrm)
    return tang, nrm, binorm


def _sweep(unit_pos: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Bend the normalised straight tube onto `curve` using a transported frame."""
    _, nrm, binorm = _frames(curve)
    t = unit_pos[:, 2]
    idx = np.clip((t * (len(curve) - 1)).astype(int), 0, len(curve) - 1)
    frac = t * (len(curve) - 1) - idx
    nxt = np.clip(idx + 1, 0, len(curve) - 1)

    centre = curve[idx] + (curve[nxt] - curve[idx]) * frac[:, None]
    nn = nrm[idx]
    bb = binorm[idx]
    return (centre
            + FIBER_RADIUS * unit_pos[:, 0:1] * nn
            + FIBER_RADIUS * unit_pos[:, 1:2] * bb)


def _sample_periodic(mesh, grid):
    """Attach von Mises at each point, wrapping into the cell before sampling.

    Fibers whose sinusoid carries them past a transverse face are rendered where they
    actually sit, but the stress field is periodic, so the value must be read from the
    wrapped position. Sampling the raw coordinate instead returns 0 outside the grid
    and paints those stretches dead purple.
    """
    probe = pv.PolyData(np.mod(mesh.points, DOMAIN))
    mesh["von_mises_GPa"] = probe.sample(grid)["von_mises_GPa"]
    return mesh


def main(paper: bool = False, scalar_bar: bool = True, out: Path | None = None) -> float:
    """Render the scene and return the top of the colour scale in GPa.

    scalar_bar=False leaves the bar off so a caller can draw its own in the house typeface
    (paper_fig06_stress_field.py does); out overrides the default output path.
    """
    vm = _solve_field()
    grid = pv.ImageData(dimensions=(N + 1,) * 3, spacing=(DOMAIN / N,) * 3)
    grid.cell_data["von_mises_GPa"] = vm.ravel(order="F")
    grid = grid.cell_data_to_point_data()

    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    unit_pos, bonds = _straight_tube()
    print(f"{len(geom.fibers)} fibers x {len(unit_pos)} atoms "
          f"= {len(geom.fibers) * len(unit_pos)} atoms", flush=True)

    window = PAPER_WINDOW if paper else (1700, 1500)
    k = window[0] / 1700
    p = pv.Plotter(off_screen=True, window_size=window)
    p.set_background(PAPER_BG if paper else BG)
    p.add_mesh(pv.Box(bounds=(0, DOMAIN, 0, DOMAIN, 0, DOMAIN)), style="wireframe",
               color=PAPER_BOX if paper else BOX_COLOR, opacity=0.55, line_width=2 * k)

    vmax = float(np.percentile(vm, 98.0))
    # print: twelve discrete bands, the contour convention of FE post-processors, so a
    # level can be read against the bar. The dark web render keeps the smooth ramp.
    n_colors = PAPER_BANDS if paper else 256
    for fib in geom.fibers:
        curve = fiber_polyline(fib, DOMAIN, geom.n_samples)
        atoms = _sweep(unit_pos, curve)

        cloud = _sample_periodic(pv.PolyData(atoms), grid)
        spheres = cloud.glyph(scale=False, orient=False, geom=pv.Sphere(
            radius=0.055, theta_resolution=10, phi_resolution=10))
        p.add_mesh(spheres, scalars="von_mises_GPa", cmap=CMAP, clim=(0.0, vmax),
                   n_colors=n_colors, smooth_shading=True, specular=0.3, specular_power=18,
                   show_scalar_bar=False)

        lines = np.hstack([np.full((len(bonds), 1), 2), bonds]).ravel()
        tubes = _sample_periodic(
            pv.PolyData(atoms, lines=lines).tube(radius=0.016, n_sides=5), grid)
        p.add_mesh(tubes, scalars="von_mises_GPa", cmap=CMAP, clim=(0.0, vmax),
                   n_colors=n_colors, show_scalar_bar=False)

    if scalar_bar:
        p.add_scalar_bar(title="von Mises (GPa)", color=PAPER_INK if paper else "white",
                         n_labels=5, width=0.04, height=0.40, position_x=0.90, position_y=0.30,
                         vertical=True, title_font_size=round(26 * k),
                         label_font_size=round(22 * k))
    p.add_light(pv.Light(position=(1.0, 1.0, 1.2), color="white", intensity=0.45))
    p.camera_position = "yz"
    p.camera.azimuth = 34
    p.camera.elevation = 16
    p.reset_camera()
    p.camera.zoom(1.05)

    if out is None:
        out = (OUT_DIR / "F06-stress-field.png" if paper
               else OUT_DIR / "not-in-paper" / "fig-wavy-stress-atomistic.png")
    p.screenshot(str(out))
    p.close()
    print("Wrote:", out)
    return vmax


if __name__ == "__main__":
    import sys

    main(paper="--paper" in sys.argv)
