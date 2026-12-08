"""Anisotropic extension of the FFT homogenizer (ICMEM round 2.

The solver of record, src/uq/rve_fft.py, stores two isotropic Lame fields. A multi-walled tube is
not isotropic: it is stiff along its axis and soft in the shear that slides one wall over the next
(Stein and Wardle 2016 take a tube shear modulus near 3 GPa against an axial 1 TPa). This module
solves the same periodic Lippmann-Schwinger problem with a full 6 x 6 stiffness per voxel, so a
transversely isotropic tube can follow its own curved axis.

What is reused, unchanged, from rve_fft.py: the Green operator of the isotropic reference medium
(classical or Willot's rotated scheme), the equilibrium residual and the Voigt load cases. The basic
scheme (Moulinec and Suquet 1998) needs only that the reference is isotropic, not the phases. With
isotropic input and the same reference medium this path reproduces rve_fft.py to round-off (tested).

Notation: stiffness matrices are Voigt (engineering shear strains), order xx, yy, zz, yz, xz, xy, as
in rve_stiffness.py. Inside the iteration the per-voxel products use the Mandel form, in which a
rotation is an orthogonal 6 x 6 matrix.

Default reference medium for anisotropic fields: lam0 = 0 and 2 mu0 = (a_min + a_max) / 2, with
a_min and a_max the extreme Mandel eigenvalues over all voxels; the basic scheme then contracts at
the rate (a_max - a_min) / (a_max + a_min) (Moulinec and Suquet 1998, Sec. 2.4).
"""
from __future__ import annotations

import numpy as np

from src.uq.rve_fft import _apply_green, _frequency_grids, _stress_to_voigt, _voigt_unit_strains, lame_from_E_nu

_SQ2 = np.sqrt(2.0)
_W = np.array([1.0, 1.0, 1.0, _SQ2, _SQ2, _SQ2])        # Voigt (engineering) -> Mandel scaling
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def isotropic_voigt(E: float, nu: float) -> np.ndarray:
    """6 x 6 Voigt stiffness of an isotropic material."""
    lam, mu = lame_from_E_nu(E, nu)
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[[0, 1, 2], [0, 1, 2]] = lam + 2 * mu
    C[[3, 4, 5], [3, 4, 5]] = mu
    return C


def transversely_isotropic_voigt(e_l: float, e_t: float, nu_lt: float, nu_tt: float, g_lt: float) -> np.ndarray:
    """6 x 6 Voigt stiffness of a transversely isotropic material whose symmetry axis is z.

    e_l: axial modulus; e_t: transverse modulus; nu_lt: Poisson ratio, transverse contraction under
    axial load; nu_tt: Poisson ratio in the transverse plane; g_lt: shear modulus in planes that
    contain the axis (yz and xz)."""
    S = np.zeros((6, 6))
    S[0, 0] = S[1, 1] = 1.0 / e_t
    S[2, 2] = 1.0 / e_l
    S[0, 1] = S[1, 0] = -nu_tt / e_t
    S[0, 2] = S[2, 0] = S[1, 2] = S[2, 1] = -nu_lt / e_l
    S[3, 3] = S[4, 4] = 1.0 / g_lt
    S[5, 5] = 2.0 * (1.0 + nu_tt) / e_t
    C = np.linalg.inv(S)
    if np.any(np.linalg.eigvalsh(0.5 * (C + C.T)) <= 0):
        raise ValueError("transversely isotropic constants are not positive definite")
    return 0.5 * (C + C.T)


def rotation_e3_to(t: np.ndarray) -> np.ndarray:
    """Proper rotation(s) taking e_z onto the unit vector(s) t, shape (3,) or (n, 3).

    Rodrigues' formula about e_z x t; antiparallel t is handled by a half-turn about x."""
    t = np.asarray(t, dtype=float)
    single = t.ndim == 1
    t = np.atleast_2d(t)
    t = t / np.linalg.norm(t, axis=1, keepdims=True)
    v = np.stack([-t[:, 1], t[:, 0], np.zeros(len(t))], axis=1)   # e_z x t
    c = t[:, 2]
    K = np.zeros((len(t), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -v[:, 2], v[:, 1]
    K[:, 1, 0], K[:, 1, 2] = v[:, 2], -v[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -v[:, 1], v[:, 0]
    anti = c < -1.0 + 1e-12
    denom = np.where(anti, 1.0, 1.0 + c)
    R = np.eye(3)[None] + K + np.einsum("nij,njk->nik", K, K) / denom[:, None, None]
    R[anti] = np.diag([1.0, -1.0, -1.0])
    return R[0] if single else R


def _mandel_rotation(R: np.ndarray) -> np.ndarray:
    """6 x 6 Mandel rotation matrix (batched): a'_a = Q_ab a_b for a' = R a R^T."""
    R = np.asarray(R, dtype=float)
    Q = np.empty(R.shape[:-2] + (6, 6))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, m) in enumerate(_PAIRS):
            if k == m:
                val = R[..., i, k] * R[..., j, m]
            else:
                val = (R[..., i, k] * R[..., j, m] + R[..., i, m] * R[..., j, k]) / _SQ2
            if i != j:
                val = val * _SQ2
            Q[..., a, b] = val
    return Q


def voigt_to_mandel(C: np.ndarray) -> np.ndarray:
    """Voigt stiffness (..., 6, 6) to Mandel."""
    return C * _W[:, None] * _W[None, :]


def mandel_to_voigt(C: np.ndarray) -> np.ndarray:
    return C / (_W[:, None] * _W[None, :])


def rotate_voigt(C: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Voigt stiffness C (6, 6), or a batch (n, 6, 6), rotated by R (3, 3) or (n, 3, 3)."""
    Q = _mandel_rotation(R)
    CM = voigt_to_mandel(C)
    return mandel_to_voigt(np.einsum("...ab,...bc,...dc->...ad", Q, CM, Q))


def lame_fields_to_voigt_field(lam: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """(6, 6, *shape) Voigt stiffness field from isotropic Lame fields."""
    C = np.zeros((6, 6) + lam.shape)
    for i in range(3):
        for j in range(3):
            C[i, j] = lam
        C[i, i] = lam + 2 * mu
        C[i + 3, i + 3] = mu
    return C


def _eps_to_mandel(eps: np.ndarray) -> np.ndarray:
    return np.stack([eps[0, 0], eps[1, 1], eps[2, 2],
                     _SQ2 * eps[1, 2], _SQ2 * eps[0, 2], _SQ2 * eps[0, 1]])


def _mandel_to_tensor(s: np.ndarray) -> np.ndarray:
    out = np.empty((3, 3) + s.shape[1:])
    out[0, 0], out[1, 1], out[2, 2] = s[0], s[1], s[2]
    out[1, 2] = out[2, 1] = s[3] / _SQ2
    out[0, 2] = out[2, 0] = s[4] / _SQ2
    out[0, 1] = out[1, 0] = s[5] / _SQ2
    return out


def default_reference(CM_field: np.ndarray) -> tuple[float, float]:
    """(lam0, mu0) = (0, (a_min + a_max) / 4) from the extreme Mandel eigenvalues of the field."""
    flat = np.moveaxis(CM_field.reshape(6, 6, -1), -1, 0)
    lo, hi = np.inf, -np.inf
    for start in range(0, len(flat), 200_000):
        ev = np.linalg.eigvalsh(flat[start:start + 200_000])
        lo, hi = min(lo, float(ev[:, 0].min())), max(hi, float(ev[:, -1].max()))
    if lo <= 0:
        raise ValueError("stiffness field is not positive definite everywhere")
    return 0.0, 0.25 * (lo + hi)


def homogenize_fft_aniso(
    CM_field: np.ndarray,
    macro_strain: np.ndarray,
    lam0: float,
    mu0: float,
    tol: float = 1e-6,
    max_iter: int = 1000,
    scheme: str = "classical",
) -> tuple[np.ndarray, dict]:
    """Macro stress (3 x 3) for an imposed macro strain on the Mandel stiffness field (6, 6, *shape).

    The iteration is that of rve_fft.homogenize_fft with sigma = C : eps per voxel."""
    shape = CM_field.shape[2:]
    k = np.stack(_frequency_grids(shape, scheme))
    E = np.asarray(macro_strain, dtype=float)
    eps = np.empty((3, 3) + shape)
    for i in range(3):
        for j in range(3):
            eps[i, j] = E[i, j]

    def stress(e: np.ndarray) -> np.ndarray:
        return _mandel_to_tensor(np.einsum("ab...,b...->a...", CM_field, _eps_to_mandel(e)))

    error, it = np.inf, 0
    for it in range(1, max_iter + 1):
        sigma = stress(eps)
        shat = np.fft.fftn(sigma, axes=(-3, -2, -1))
        div = np.einsum("j...,ij...->i...", k, shat)
        s0 = shat[:, :, 0, 0, 0]
        den = np.sqrt(np.sum(np.abs(s0) ** 2))
        error = float(np.sqrt(np.sum(np.abs(div) ** 2)) / den) if den > 0 else 0.0
        if not np.isfinite(error):
            raise FloatingPointError(f"FFT iteration diverged at iter {it} (lam0={lam0:.4g}, mu0={mu0:.4g})")
        if error < tol:
            break
        tr = eps[0, 0] + eps[1, 1] + eps[2, 2]
        c0eps = 2.0 * mu0 * eps
        for d in range(3):
            c0eps[d, d] += lam0 * tr
        fluct = _apply_green(sigma - c0eps, k, lam0, mu0)
        for i in range(3):
            for j in range(3):
                eps[i, j] = E[i, j] + fluct[i, j]

    sigma = stress(eps)
    macro = np.array([[float(sigma[i, j].mean()) for j in range(3)] for i in range(3)])
    return macro, {"iterations": it, "error": error}


def full_stiffness_tensor_fft_aniso(
    C_field: np.ndarray,
    tol: float = 1e-6,
    max_iter: int = 1000,
    scheme: str = "classical",
    lam0: float | None = None,
    mu0: float | None = None,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[dict]]:
    """Homogenized 6 x 6 Voigt stiffness of a Voigt stiffness field (6, 6, Nx, Ny, Nz).

    Pass lam0 and mu0 to fix the reference medium (as rve_fft does for isotropic fields); left out,
    the eigenvalue rule of default_reference is used."""
    CM = voigt_to_mandel(np.moveaxis(C_field, (0, 1), (-2, -1)))
    CM = np.ascontiguousarray(np.moveaxis(CM, (-2, -1), (0, 1)))
    if lam0 is None or mu0 is None:
        lam0, mu0 = default_reference(CM)
    C = np.zeros((6, 6))
    infos: list[dict] = []
    for col, macro in enumerate(_voigt_unit_strains()):
        sigma, info = homogenize_fft_aniso(CM, macro, lam0, mu0, tol=tol, max_iter=max_iter, scheme=scheme)
        C[:, col] = _stress_to_voigt(sigma)
        infos.append({**info, "lam0": lam0, "mu0": mu0})
    return (C, infos) if return_info else C
