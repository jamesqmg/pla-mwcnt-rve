"""Atomistic multi-wall carbon nanotube (MWCNT) geometry + render for the
LinkedIn primer visual upgrade (Tier B).

The FE/FFT solve treats each fiber as a continuum tube; this module is the
ILLUSTRATIVE render only -- a real hexagonal-graphene-lattice MWCNT (the
"benzene-ring" look), built from concentric armchair nanotubes via ASE and bent
along the same sinusoidal waviness convention as the solve geometry
(w = amplitude/wavelength). Concentric armchair walls (5,5)/(10,10)/(15,15) sit
at radii 3.39/6.78/10.17 A -> 3.39 A wall spacing = the real graphene interlayer.

Dark/gold theme matches the rest of the primer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.build import nanotube
from scipy.spatial import cKDTree

DARK_BG = "#0d0d0f"
GOLD = "#C0912C"
CARBON = "#9aa0a6"      # graphite grey
BOND_COLOR = "#6f7479"
CC_MAX = 1.75           # C-C bond upper cutoff (A); graphene C-C ~1.42 A
DEFAULT_WALLS = ((5, 5), (10, 10), (15, 15))


@dataclass(frozen=True)
class MWCNT:
    positions: np.ndarray  # (N,3) atom coordinates (A), possibly bent
    bonds: np.ndarray      # (M,2) atom-index pairs
    wall_id: np.ndarray    # (N,) which wall each atom belongs to


def build_mwcnt(
    length: int = 30,
    walls: tuple[tuple[int, int], ...] = DEFAULT_WALLS,
    waviness: float = 0.0,
    n_waves: float = 2.0,
    phase: float = 0.0,
    wave_angle: float = 0.0,
    axis: int = 2,
) -> MWCNT:
    """Concentric armchair MWCNT, optionally bent to a sinusoidal centerline.

    Bonds are computed on the STRAIGHT tube (so gentle bending doesn't spuriously
    make/break them), then the whole structure is displaced transversely by
    amplitude a = waviness * wavelength. `wave_angle` sets which transverse
    direction it oscillates along, matching the per-fiber random `wave_dir` in
    src/uq/rve_wavy_geometry.generate_wavy_fiber_geometry -- the solve geometry
    gives every fiber its own oscillation plane, so a render that pins them all
    to one axis under-represents what was actually computed. Default 0.0 keeps
    the original single-axis behaviour. `length` is the ASE repeat count
    (z-span ~ 2.46 A * length)."""
    pos_list, wall_list = [], []
    for wid, (n, m) in enumerate(walls):
        tube = nanotube(n, m, length=length)
        p = tube.get_positions()
        pos_list.append(p)
        wall_list.append(np.full(len(p), wid))
    pos = np.concatenate(pos_list, axis=0)
    wall_id = np.concatenate(wall_list, axis=0)

    # Bonds within each wall (inter-wall spacing 3.39 A > CC_MAX, so no cross bonds).
    tree = cKDTree(pos)
    pairs = tree.query_pairs(CC_MAX, output_type="ndarray")

    # Bend: sinusoidal transverse displacement along the tube axis.
    if waviness > 0.0:
        z = pos[:, axis]
        span = np.ptp(z)
        wavelength = span / n_waves if n_waves > 0 else span
        amp = waviness * wavelength
        transverse = [a for a in range(3) if a != axis]
        offset = amp * np.sin(2.0 * np.pi * z / wavelength + phase)
        pos = pos.copy()
        pos[:, transverse[0]] += offset * np.cos(wave_angle)
        pos[:, transverse[1]] += offset * np.sin(wave_angle)

    return MWCNT(positions=pos, bonds=pairs, wall_id=wall_id)


def place_mwcnt_cell(centers_xy, length=30, waviness=0.0, n_waves=2.0,
                     walls=((5, 5), (10, 10)), seed=5, wave_angles=None):
    """Place several MWCNTs at transverse (x,y) centers (aligned along z), each
    optionally wavy. Returns (tubes, bounds) where tubes is a list of
    (positions, bonds) and bounds is the fitted (xmin,xmax,ymin,ymax,zmin,zmax)
    for drawing an illustrative RVE box. Thinner 2-wall default keeps fibers
    distinct and the atom count modest for multi-fiber cells."""
    rng = np.random.default_rng(seed)
    tubes = []
    for idx, (cx, cy) in enumerate(centers_xy):
        # Both phase AND oscillation direction are randomised per fiber, mirroring
        # generate_wavy_fiber_geometry: that per-fiber random wave_dir is what makes
        # a real wavy RVE read as randomly tangled instead of a row of matched sine
        # curves. Amplitude and wavelength stay common to all fibers, because the
        # solve fixes them from w and n_waves.
        phase = 0.0 if waviness == 0.0 else float(rng.uniform(0, 2 * np.pi))
        if wave_angles is not None:
            wave_angle = float(wave_angles[idx % len(wave_angles)])
        else:
            wave_angle = 0.0 if waviness == 0.0 else float(rng.uniform(0, 2 * np.pi))
        mw = build_mwcnt(length=length, waviness=waviness, n_waves=n_waves,
                         walls=walls, phase=phase, wave_angle=wave_angle)
        pos = mw.positions.copy()
        pos[:, 0] += cx
        pos[:, 1] += cy
        tubes.append((pos, mw.bonds))
    allp = np.concatenate([t[0] for t in tubes])
    lo, hi = allp.min(0), allp.max(0)
    pad = 5.0
    bounds = (lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, lo[2], hi[2])
    return tubes, bounds


def add_mwcnt_to_plotter(p, positions, bonds, atom_radius=0.52, bond_radius=0.13) -> None:
    """Add one MWCNT (glossy graphite atoms + bonds) to an existing plotter."""
    import pyvista as pv

    cloud = pv.PolyData(positions)
    sph = cloud.glyph(scale=False, orient=False,
                      geom=pv.Sphere(radius=atom_radius, theta_resolution=18, phi_resolution=18))
    p.add_mesh(sph, color="#c8cdd2", specular=0.85, specular_power=30,
               smooth_shading=True, ambient=0.32, diffuse=0.85, metallic=0.15)
    if len(bonds):
        lines = np.hstack([np.full((len(bonds), 1), 2), bonds]).ravel()
        poly = pv.PolyData(positions, lines=lines)
        p.add_mesh(poly.tube(radius=bond_radius, n_sides=8), color=BOND_COLOR,
                   specular=0.5, ambient=0.3)


def _themed_lights(p) -> None:
    """Graphite-grey + gold-rim lighting (the chosen aesthetic): gold key, cool fill."""
    import pyvista as pv

    p.enable_eye_dome_lighting()
    p.add_light(pv.Light(position=(-1, 1, 0.6), color=GOLD, intensity=0.6))
    p.add_light(pv.Light(position=(1, -0.5, 0.8), color="#4a6a8a", intensity=0.35))


def render_mwcnts(tubes, out_path, window_size=(1920, 900), zoom=1.2,
                  horizontal=True, off_screen=True) -> None:
    """Render MWCNT(s) to a PNG in the canonical dark / graphite-grey / gold-rim style.
    `horizontal` swaps the tube axis to screen-horizontal for hero framing."""
    import pyvista as pv

    p = pv.Plotter(off_screen=off_screen, window_size=window_size)
    p.set_background(DARK_BG)
    for mw in tubes:
        pos = mw.positions.copy()
        if horizontal:
            pos[:, [0, 2]] = pos[:, [2, 0]]
        add_mwcnt_to_plotter(p, pos, mw.bonds)
    _themed_lights(p)
    p.camera_position = "xz"
    p.reset_camera()
    p.camera.zoom(zoom)
    p.screenshot(out_path)
    p.close()


if __name__ == "__main__":
    mw = build_mwcnt(length=52, waviness=0.15, n_waves=1.5)
    print(f"MWCNT: {len(mw.positions)} atoms, {len(mw.bonds)} bonds, {len(set(mw.wall_id))} walls")
    render_mwcnts([mw], "cache/_mwcnt_hero.png")
    print("wrote figures/out/_mwcnt_hero.png")
