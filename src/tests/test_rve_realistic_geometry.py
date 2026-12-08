"""Tests for src/uq/rve_realistic_geometry.py (ICMEM round 2: the cells of the realism
build-up in our own code. Written before the module.

  1. A sinusoidal cell passed through the new voxeliser gives exactly the fraction field of the
     solver of record's voxeliser (voxelize_wavy_fibers with axial_images=True).
  2. Hollow tubes and shells: phase fractions add up, and the volumes match the annulus and shell.
  3. Each voxel carries the tangent of its tube.
  4. Random periodic centrelines close across the seam, hit the target tortuosity, and never fold.
  5. Random cells do not overlap and reach the target volume fraction.
  6. The stiffness field of a straight transversely isotropic tube gives the axial rule of mixtures.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.uq.rve_fft import lame_from_E_nu, voxelize_wavy_fibers
from src.uq.rve_fft_aniso import full_stiffness_tensor_fft_aniso, isotropic_voigt, transversely_isotropic_voigt
from src.uq.rve_realistic_geometry import (
    TubeCell,
    cell_from_wavy,
    generate_random_tube_cell,
    min_curvature_radius,
    periodic_random_centreline,
    stiffness_field,
    tortuosity,
    voxelize_tubes,
)
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry

MATRIX = (3.023, 0.35)
FIBER = (1000.0, 0.2)


def _straight_cell(domain: float = 4.0, length: float = 4.0) -> TubeCell:
    z = np.linspace(0.0, length, 9)
    poly = np.stack([np.full_like(z, domain / 2), np.full_like(z, domain / 2), z], axis=1)
    return TubeCell(polylines=(poly,), domain_size=domain, axial_length=length)


def test_sinusoidal_cell_reproduces_solver_of_record_voxeliser():
    rng = np.random.default_rng(2026)
    geom = generate_wavy_fiber_geometry(rng=rng, domain_size=12.0, target_vf=0.07, waviness_ratio=0.2,
                                        n_waves=3, n_samples=40)
    n, ss = 16, 2
    lam, mu, vf = voxelize_wavy_fibers(geom, n, MATRIX, FIBER, supersample=ss, axial_images=True)
    (_, mm), (_, mf) = lame_from_E_nu(*MATRIX), lame_from_E_nu(*FIBER)
    phi_ref = (mu - mm) / (mf - mm)
    phases = voxelize_tubes(cell_from_wavy(geom), n, supersample=ss)
    assert np.allclose(phases.wall, phi_ref, atol=1e-12)
    assert phases.wall.mean() == pytest.approx(vf, abs=1e-12)
    assert not phases.lumen.any() and not phases.shell.any()


def test_hollow_tube_and_shell_fractions():
    cell = _straight_cell()
    ph = voxelize_tubes(cell, 40, supersample=4, inner_radius=0.3125, shell_thickness=0.1)
    total = ph.wall + ph.lumen + ph.shell
    assert np.all(total <= 1.0 + 1e-12) and np.all(ph.wall >= 0)
    area = cell.domain_size**2
    assert ph.lumen.mean() * area == pytest.approx(np.pi * 0.3125**2, rel=0.03)
    assert ph.wall.mean() * area == pytest.approx(np.pi * (0.5**2 - 0.3125**2), rel=0.03)
    assert ph.shell.mean() * area == pytest.approx(np.pi * (0.6**2 - 0.5**2), rel=0.05)


def test_voxel_tangents_follow_the_tube():
    cell = _straight_cell()
    ph = voxelize_tubes(cell, 16, supersample=2)
    inside = ph.wall > 0
    assert np.allclose(ph.tangent[:, inside].T, [0.0, 0.0, 1.0])
    rng = np.random.default_rng(2026)
    geom = generate_wavy_fiber_geometry(rng=rng, domain_size=12.0, target_vf=0.07, waviness_ratio=0.2,
                                        n_waves=3, n_samples=80)
    ph = voxelize_tubes(cell_from_wavy(geom), 24, supersample=2)
    full = ph.wall > 0.99
    t = ph.tangent[:, full]
    assert np.allclose(np.linalg.norm(t, axis=0), 1.0)
    assert np.all(t[2] > 0.3)            # w = 0.2: steepest slope 2 pi w = 1.26, cos = 0.62
    assert np.abs(t[0]).max() > 0.4      # and they do tilt


def test_periodic_random_centreline_properties():
    rng = np.random.default_rng(11)
    poly = periodic_random_centreline(rng, base=np.array([3.0, 4.0]), length=12.0, n_samples=240,
                                      persistence=4.0 / (2 * np.pi), tortuosity_target=1.25,
                                      lambda_min=4.0, min_radius=0.5)
    assert poly.shape == (241, 3)
    assert np.allclose(poly[0, :2], poly[-1, :2])
    assert poly[-1, 2] == pytest.approx(12.0)
    assert tortuosity(poly) == pytest.approx(1.25, rel=2e-3)
    assert min_curvature_radius(poly) >= 0.5 - 1e-9
    again = periodic_random_centreline(np.random.default_rng(11), base=np.array([3.0, 4.0]), length=12.0,
                                       n_samples=240, persistence=4.0 / (2 * np.pi), tortuosity_target=1.25,
                                       lambda_min=4.0, min_radius=0.5)
    assert np.array_equal(poly, again)


def test_min_curvature_radius_of_a_circle_arc():
    s = np.linspace(0, np.pi / 2, 200)
    arc = np.stack([2 * np.cos(s), 2 * np.sin(s), np.zeros_like(s)], axis=1)
    assert min_curvature_radius(arc) == pytest.approx(2.0, rel=1e-3)


def test_random_cell_no_overlap_and_volume_fraction():
    rng = np.random.default_rng(5)
    cell = generate_random_tube_cell(rng, domain_size=12.0, axial_length=12.0, target_vf=0.07,
                                     tortuosity_target=1.25, persistence=4.0 / (2 * np.pi), lambda_min=4.0,
                                     n_samples=120)
    tube_vol = sum(np.pi * 0.25 * tortuosity(p) * 12.0 for p in cell.polylines)
    assert tube_vol / 12.0**3 == pytest.approx(0.07, abs=0.008)
    # minimum centreline separation over all pairs and transverse images
    from src.uq.rve_geometry import closest_points_segment_segment
    polys = cell.polylines
    best = np.inf
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            for su in (-1, 0, 1):
                for sv in (-1, 0, 1):
                    q = polys[j] + np.array([su * 12.0, sv * 12.0, 0.0])
                    if np.hypot(*(polys[i][0, :2] - q[0, :2])) > 10:
                        continue
                    for a in range(0, len(polys[i]) - 1, 2):
                        for b in range(max(0, a - 6), min(len(q) - 1, a + 7)):
                            d = closest_points_segment_segment(polys[i][a], polys[i][a + 1], q[b], q[b + 1])
                            best = min(best, d)
    assert best >= 1.0 - 1e-6


def test_straight_anisotropic_tube_axial_rule_of_mixtures():
    cell = _straight_cell(domain=4.0, length=4.0)
    ph = voxelize_tubes(cell, 12, supersample=2)
    C_wall = transversely_isotropic_voigt(e_l=1000.0, e_t=40.0, nu_lt=0.2, nu_tt=0.3, g_lt=3.1)
    field = stiffness_field(ph, isotropic_voigt(*MATRIX), C_wall)
    C = full_stiffness_tensor_fft_aniso(field, tol=1e-6, max_iter=5000, scheme="willot")
    e1, _ = engineering_constants(C, axial=2)
    vf = ph.wall.mean()
    assert e1 == pytest.approx(vf * 1000.0 + (1 - vf) * MATRIX[0], rel=0.02)


def test_stiffness_field_isotropic_matches_lame_mixing():
    rng = np.random.default_rng(2026)
    geom = generate_wavy_fiber_geometry(rng=rng, domain_size=12.0, target_vf=0.07, waviness_ratio=0.2,
                                        n_waves=3, n_samples=40)
    lam, mu, _ = voxelize_wavy_fibers(geom, 12, MATRIX, FIBER, supersample=2, axial_images=True)
    ph = voxelize_tubes(cell_from_wavy(geom), 12, supersample=2)
    field = stiffness_field(ph, isotropic_voigt(*MATRIX), isotropic_voigt(*FIBER))
    assert np.allclose(field[0, 1], lam) and np.allclose(field[3, 3], mu)
    assert np.allclose(field[0, 0], lam + 2 * mu)


def test_single_wavelength_centreline_has_one_mode():
    poly = periodic_random_centreline(np.random.default_rng(3), base=np.zeros(2), length=12.0, n_samples=480,
                                      persistence=4.0 / (2 * np.pi), tortuosity_target=1.2, lambda_min=4.0,
                                      min_radius=0.5, lambda_max=4.0)
    for k in (0, 1):
        spec = np.abs(np.fft.rfft(poly[:-1, k]))
        assert np.argmax(spec[1:]) + 1 == 3
        assert spec[1:].sum() - spec[3] < 1e-6 * spec[3]
    assert tortuosity(poly) == pytest.approx(1.2, rel=2e-3)


def test_point_overlap_mode_keeps_tubes_apart():
    rng = np.random.default_rng(9)
    cell = generate_random_tube_cell(rng, domain_size=8.0, axial_length=16.0, target_vf=0.12,
                                     tortuosity_target=1.09, persistence=8.0 / (2 * np.pi), lambda_min=8.0,
                                     n_samples=160, overlap="points", point_spacing=0.1)
    from src.uq.rve_geometry import closest_points_segment_segment
    polys, best = cell.polylines, np.inf
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            for su in (-1, 0, 1):
                for sv in (-1, 0, 1):
                    for sa in (-1, 0, 1):
                        q = polys[j] + np.array([su * 8.0, sv * 8.0, sa * 16.0])
                        if np.abs(polys[i][:, None, :2] - q[None, ::8, :2]).max(axis=2).min() > 4:
                            continue
                        for a in range(len(polys[i]) - 1):
                            for b in range(max(0, a - 3), min(len(q) - 1, a + 4)):
                                best = min(best, closest_points_segment_segment(polys[i][a], polys[i][a + 1],
                                                                                q[b], q[b + 1]))
    assert len(polys) == 9         # round(0.12 * 8 * 8 * 16 / (pi / 4 * 16 * 1.09))
    assert best >= 1.0 - 1e-9
