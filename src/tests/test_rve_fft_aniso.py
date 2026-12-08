"""Tests for the anisotropic FFT homogenizer (src/uq/rve_fft_aniso.py), ICMEM round 2.

Written before the module. Gates:
  1. A homogeneous anisotropic cell, at any orientation, returns its own stiffness.
  2. A straight laminate of an isotropic and a rotated transversely isotropic phase matches the
     closed form (partial inversion: in-plane strains and the tractions on the layer plane are
     continuous across the layers).
  3. Isotropic fields: the anisotropic path, with the same reference medium, reproduces the solver
     of record (src/uq/rve_fft.py) to round-off, and that solver itself is untouched.
  4. Rotation helpers: rotating about the symmetry axis changes nothing; mapping e_z to a tangent
     t carries the stiff axis onto t.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.uq.rve_fft import full_stiffness_tensor_fft, lame_from_E_nu
from src.uq.rve_fft_aniso import (
    full_stiffness_tensor_fft_aniso,
    isotropic_voigt,
    lame_fields_to_voigt_field,
    rotate_voigt,
    rotation_e3_to,
    transversely_isotropic_voigt,
)

MATRIX = (3.023, 0.35)
TUBE = dict(e_l=1000.0, e_t=40.0, nu_lt=0.2, nu_tt=0.3, g_lt=3.1)


def _tilted_tangent() -> np.ndarray:
    t = np.array([0.3, -0.5, 0.8])
    return t / np.linalg.norm(t)


def _field(C: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    return np.broadcast_to(C[:, :, None, None, None], (6, 6) + shape).copy()


# --- helpers ---------------------------------------------------------------------------------

def test_isotropic_voigt_matches_lame():
    lam, mu = lame_from_E_nu(*MATRIX)
    C = isotropic_voigt(*MATRIX)
    assert C[0, 0] == pytest.approx(lam + 2 * mu)
    assert C[0, 1] == pytest.approx(lam)
    assert C[3, 3] == pytest.approx(mu)


def test_transversely_isotropic_engineering_constants():
    C = transversely_isotropic_voigt(**TUBE)
    S = np.linalg.inv(C)
    assert 1 / S[2, 2] == pytest.approx(TUBE["e_l"], rel=1e-10)
    assert 1 / S[0, 0] == pytest.approx(TUBE["e_t"], rel=1e-10)
    assert 1 / S[3, 3] == pytest.approx(TUBE["g_lt"], rel=1e-10)   # yz: contains the axis
    assert 1 / S[4, 4] == pytest.approx(TUBE["g_lt"], rel=1e-10)   # xz
    assert 1 / S[5, 5] == pytest.approx(TUBE["e_t"] / (2 * (1 + TUBE["nu_tt"])), rel=1e-10)
    assert -S[2, 0] / S[2, 2] == pytest.approx(TUBE["nu_lt"], rel=1e-10)
    assert np.allclose(C, C.T)
    assert np.all(np.linalg.eigvalsh(C) > 0)


def test_rotation_maps_e3_to_tangent():
    t = _tilted_tangent()
    R = rotation_e3_to(t)
    assert np.allclose(R @ np.array([0.0, 0.0, 1.0]), t)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(rotation_e3_to(np.array([0.0, 0.0, 1.0])), np.eye(3))
    assert np.allclose(rotation_e3_to(np.array([0.0, 0.0, -1.0])) @ np.array([0, 0, 1.0]), [0, 0, -1.0])


def test_rotation_batch_matches_single():
    ts = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], list(_tilted_tangent())])
    Rs = rotation_e3_to(ts)
    for t, R in zip(ts, Rs):
        assert np.allclose(R, rotation_e3_to(t))


def test_rotated_stiff_axis_lies_along_tangent():
    t = _tilted_tangent()
    C = rotate_voigt(transversely_isotropic_voigt(**TUBE), rotation_e3_to(t))
    S = np.linalg.inv(C)
    # directional Young's modulus 1 / (n.n : S : n.n) along t equals E_L
    nn = np.outer(t, t)
    # engineering Voigt: strain = S stress, stress vector of uniaxial t is nn (tensor shears)
    stress = np.array([nn[0, 0], nn[1, 1], nn[2, 2], nn[1, 2], nn[0, 2], nn[0, 1]])
    strain = S @ stress
    axial_strain = strain[:3] @ stress[:3] + strain[3:] @ stress[3:]
    assert 1 / axial_strain == pytest.approx(TUBE["e_l"], rel=1e-9)


def test_isotropic_is_rotation_invariant_and_ti_invariant_about_axis():
    C_iso = isotropic_voigt(*MATRIX)
    R = rotation_e3_to(_tilted_tangent())
    assert np.allclose(rotate_voigt(C_iso, R), C_iso)
    C_ti = transversely_isotropic_voigt(**TUBE)
    a = 0.7
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    assert np.allclose(rotate_voigt(C_ti, Rz), C_ti)


# --- gate 1: homogeneous anisotropic cell ----------------------------------------------------

@pytest.mark.parametrize("scheme", ["classical", "willot"])
def test_homogeneous_anisotropic_cell_returns_its_own_stiffness(scheme):
    C = rotate_voigt(transversely_isotropic_voigt(**TUBE), rotation_e3_to(_tilted_tangent()))
    C_eff = full_stiffness_tensor_fft_aniso(_field(C, (6, 6, 6)), tol=1e-10, scheme=scheme)
    assert np.allclose(C_eff, C, rtol=1e-8, atol=1e-8 * np.abs(C).max())


# --- gate 2: laminate closed form -------------------------------------------------------------

def _laminate_closed_form(C1: np.ndarray, f1: float, C2: np.ndarray, normal_axis: int) -> np.ndarray:
    """Exact effective Voigt stiffness of a two-phase laminate with layers normal to `normal_axis`.

    Partition the Voigt strain into N (the normal strain and the two engineering shears that
    involve the normal) and T (the rest). T strains and N stresses are uniform across layers."""
    shear_with = {0: (5, 4), 1: (5, 3), 2: (4, 3)}  # voigt shears containing the axis
    N = [normal_axis, *shear_with[normal_axis]]
    T = [k for k in range(6) if k not in N]
    phases = ((C1, f1), (C2, 1.0 - f1))

    def blk(C, a, b):
        return C[np.ix_(a, b)]

    A = sum(f * np.linalg.inv(blk(C, N, N)) for C, f in phases)
    B = sum(f * np.linalg.inv(blk(C, N, N)) @ blk(C, N, T) for C, f in phases)
    D = sum(f * blk(C, T, N) @ np.linalg.inv(blk(C, N, N)) for C, f in phases)
    E = sum(f * (blk(C, T, T) - blk(C, T, N) @ np.linalg.inv(blk(C, N, N)) @ blk(C, N, T))
            for C, f in phases)
    Ainv = np.linalg.inv(A)
    # sigma_N = Ainv (eps_N_avg + B eps_T); sigma_T = D sigma_N + E eps_T
    C_eff = np.zeros((6, 6))
    C_eff[np.ix_(N, N)] = Ainv
    C_eff[np.ix_(N, T)] = Ainv @ B
    C_eff[np.ix_(T, N)] = D @ Ainv
    C_eff[np.ix_(T, T)] = D @ Ainv @ B + E
    return C_eff


def test_laminate_closed_form_reduces_to_backus_for_isotropic_phases():
    from src.tests.test_rve_fft import _backus_laminate_C
    fib = (1000.0, 0.2)
    for ax in range(3):
        C = _laminate_closed_form(isotropic_voigt(*fib), 0.5, isotropic_voigt(*MATRIX), ax)
        assert np.allclose(C, _backus_laminate_C(fib, 0.5, MATRIX, ax), rtol=1e-10)


@pytest.mark.parametrize("normal_axis", [0, 2])
def test_anisotropic_laminate_matches_closed_form(normal_axis):
    n = 16
    C_tube = rotate_voigt(transversely_isotropic_voigt(**TUBE), rotation_e3_to(_tilted_tangent()))
    C_mat = isotropic_voigt(*MATRIX)
    field = _field(C_mat, (n, n, n))
    idx = [slice(None)] * 3
    idx[normal_axis] = slice(0, n // 4)
    sl = (slice(None), slice(None)) + tuple(idx)
    field[sl] = C_tube[:, :, None, None, None]
    C_eff = full_stiffness_tensor_fft_aniso(field, tol=1e-9, max_iter=20000, scheme="willot")
    C_exact = _laminate_closed_form(C_tube, 0.25, C_mat, normal_axis)
    assert np.allclose(C_eff, C_exact, rtol=1e-3, atol=1e-3 * np.abs(C_exact).max())


# --- gate 3: isotropic path reproduces the solver of record -----------------------------------

@pytest.mark.parametrize("scheme", ["classical", "willot"])
def test_isotropic_fields_reproduce_solver_of_record(scheme):
    rng = np.random.default_rng(7)
    n = 10
    phi = (rng.random((n, n, n)) < 0.2).astype(float)
    (lm, mm), (lf, mf) = lame_from_E_nu(*MATRIX), lame_from_E_nu(1000.0, 0.2)
    lam = (1 - phi) * lm + phi * lf
    mu = (1 - phi) * mm + phi * mf
    lam0 = 0.5 * (lam.min() + lam.max())
    mu0 = 0.5 * (mu.min() + mu.max())
    ref = full_stiffness_tensor_fft(lam, mu, domain_size=1.0, tol=1e-6, max_iter=3000, scheme=scheme)
    new = full_stiffness_tensor_fft_aniso(
        lame_fields_to_voigt_field(lam, mu), tol=1e-6, max_iter=3000, scheme=scheme, lam0=lam0, mu0=mu0)
    assert np.allclose(new, ref, rtol=1e-10, atol=1e-10 * np.abs(ref).max())


def test_default_reference_converges_on_isotropic_contrast():
    rng = np.random.default_rng(3)
    n = 10
    phi = (rng.random((n, n, n)) < 0.2).astype(float)
    (lm, mm), (lf, mf) = lame_from_E_nu(*MATRIX), lame_from_E_nu(1000.0, 0.2)
    lam = (1 - phi) * lm + phi * lf
    mu = (1 - phi) * mm + phi * mf
    ref = full_stiffness_tensor_fft(lam, mu, domain_size=1.0, tol=1e-8, max_iter=20000, scheme="willot")
    new, infos = full_stiffness_tensor_fft_aniso(
        lame_fields_to_voigt_field(lam, mu), tol=1e-8, max_iter=20000, scheme="willot", return_info=True)
    assert all(i["error"] < 1e-8 for i in infos)
    assert np.allclose(new, ref, rtol=1e-4, atol=1e-4 * np.abs(ref).max())
