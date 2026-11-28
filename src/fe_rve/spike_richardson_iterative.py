"""Richardson extrapolation, extended with the OOM-safe iterative solver.

The direct-solver Richardson run (spike_richardson.py, 2026-07-11) got composite
wavy E1/E2 at n_side 16/20/24/28 but was OOM-killed at n=32 (direct LU fill-in),
and the 4-point E1 fit was unstable/unphysical (E1_inf collapsed below the matrix
modulus -- see fe-rve-asset-inventory.md sec 12). This run uses the new
CG + AMG solver (solver="iterative", rve_solve) to push n=32/36 without OOM and
see whether the E1 sequence enters a clean asymptotic regime once the mesh is fine
enough.

Trust gate: before using any iterative point, this recomputes n=28 with the
iterative solver and asserts it matches the stored DIRECT value (22.697 GPa) to
1%. Only if that passes are the n=32/36 iterative points trustworthy.

Run:  python -m src.fe_rve.spike_richardson_iterative
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

from src.uq.rve_mesh import build_background_mesh, classify_wavy_fiber_fractions  # noqa: E402
from src.uq.rve_solve import composite_lame_fields, solve_macro_strains  # noqa: E402
from src.uq.rve_stiffness import (  # noqa: E402
    _stress_to_voigt,
    _voigt_unit_strains,
    engineering_constants,
)
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry  # noqa: E402

DOMAIN, VF, W, N_WAVES, N_SAMPLES, AXIS = 12.0, 0.07, 0.2, 3, 40, 2
E_MATRIX, NU_MATRIX = 3.023, 0.35
E_INCLUSION, NU_INCLUSION = 1000.0, 0.2
# Composite points already computed (seed 2026): 16/20/24 + n=28 direct, 32/36 iterative.
KNOWN = {
    16: (37.45, 7.117), 20: (30.29, 6.002), 24: (26.73, 5.357),
    28: (22.697302, 5.098125), 32: (20.835854, 4.920275), 36: (19.269118, 4.758824),
}
DIRECT_E1_AT_28 = 22.697302  # trust-gate reference (validates the refactored batched path)
VALIDATE_SIDE = 28
NEW_SIDES = [40]
ROOT = Path(__file__).parents[2]
OUT_JSON = ROOT / "results" / "rve_richardson_iterative.json"
OUT_PNG = Path(__file__).parents[2] / "cache" / "spike-richardson-iterative.png"


def _model(h, e_inf, c, p):
    return e_inf + c * np.power(h, p)


def _fit_einf(n_sides, values):
    h = 1.0 / np.asarray(n_sides, dtype=float)
    v = np.asarray(values, dtype=float)
    try:
        popt, _ = curve_fit(_model, h, v, p0=[v.min(), v.max() - v.min(), 1.0],
                            bounds=([0, 0, 0.3], [np.inf, np.inf, 3.0]), maxfev=20000)
        einf_free, _, p_free = popt
    except Exception:
        einf_free, p_free = np.nan, np.nan
    slope, intercept = np.polyfit(h, v, 1)
    return float(einf_free), float(p_free), float(intercept)


def _refit_and_persist(points):
    ns = sorted(points)
    e1 = [points[n][0] for n in ns]
    e2 = [points[n][1] for n in ns]
    e1_free, p1, e1_lin = _fit_einf(ns, e1)
    e2_free, p2, e2_lin = _fit_einf(ns, e2)
    print(f"  fit over n={ns}:", flush=True)
    print(f"    E1 seq {[round(x, 2) for x in e1]}", flush=True)
    print(f"    E1_inf: free-p={e1_free:.2f} (p={p1:.2f})  linear={e1_lin:.2f}", flush=True)
    print(f"    E2_inf: free-p={e2_free:.2f} (p={p2:.2f})  linear={e2_lin:.2f}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "points": {str(n): {"e1": points[n][0], "e2": points[n][1]} for n in ns},
        "E1_inf_free": e1_free, "E1_p": p1, "E1_inf_linear": e1_lin,
        "E2_inf_free": e2_free, "E2_p": p2, "E2_inf_linear": e2_lin,
    }, indent=2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    h = 1.0 / np.array(ns, dtype=float)
    hh = np.linspace(0, h.max() * 1.05, 100)
    for ax, vals, einf, p, elin, label, col in [
        (ax1, e1, e1_free, p1, e1_lin, "E_axial", "#6c3fb5"),
        (ax2, e2, e2_free, p2, e2_lin, "E_transverse", "#2a9d8f"),
    ]:
        ax.plot(h, vals, "o", color=col, ms=7, label="composite FE")
        if np.isfinite(einf):
            c_fit = (vals[-1] - einf) / (h[-1] ** p) if h[-1] > 0 else 0.0
            ax.plot(hh, einf + c_fit * hh ** p, "-", color=col, lw=1.6, label=f"fit -> {einf:.1f}")
        ax.axhline(elin, ls=":", color="#c15b1e", label=f"linear -> {elin:.1f}")
        ax.set_xlabel("h = 1 / n_elements_per_side")
        ax.set_ylabel(f"{label} (GPa)")
        ax.set_title(f"{label} Richardson extrapolation")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Composite-voxel Richardson (wavy w=0.2, CG+AMG iterative)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=130)


def _solve_side(geom, n_side):
    """Batched iterative 6-load-case solve; prints assembly time + per-case CG iters."""
    t0 = time.time()
    mesh = build_background_mesh(DOMAIN, n_side)
    phi = classify_wavy_fiber_fractions(mesh, geom)
    lame = composite_lame_fields(phi, (E_MATRIX, NU_MATRIX), (E_INCLUSION, NU_INCLUSION))
    t_asm = time.time() - t0
    iters: list[int] = []
    stresses = solve_macro_strains(
        mesh, DOMAIN, (E_MATRIX, NU_MATRIX), (E_INCLUSION, NU_INCLUSION),
        _voigt_unit_strains(), lame_fields=lame, solver="iterative", iter_counts=iters,
    )
    C = np.zeros((6, 6))
    for k, s in enumerate(stresses):
        C[:, k] = _stress_to_voigt(s)
    print(f"    [n={n_side}] DOFs~{3 * mesh.p.shape[1]}, classify+assemble {t_asm:.0f}s, "
          f"CG iters/case {iters}", flush=True)
    return engineering_constants(C, axial=AXIS)


def main():
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    print(f"fixed geometry: {len(geom.fibers)} fibers, est Vf={geom.achieved_vf:.3f}", flush=True)

    # --- Trust gate: iterative must reproduce the known direct n=28 value ---
    t0 = time.time()
    e1_28, e2_28 = _solve_side(geom, VALIDATE_SIDE)
    rel = abs(e1_28 - DIRECT_E1_AT_28) / DIRECT_E1_AT_28
    print(f"GATE n={VALIDATE_SIDE}: iterative E1={e1_28:.3f} vs direct {DIRECT_E1_AT_28:.3f} "
          f"(rel {rel:.2%}) [{time.time() - t0:.0f}s]", flush=True)
    if rel > 0.01:
        raise SystemExit(f"TRUST GATE FAILED: iterative n=28 off by {rel:.2%} (>1%); "
                         "iterative solver not validated -- not extending to n=32/36.")
    print("GATE PASSED: iterative solver reproduces direct at production scale.\n", flush=True)

    points = dict(KNOWN)
    _refit_and_persist(points)

    for n_side in NEW_SIDES:
        t0 = time.time()
        try:
            e1, e2 = _solve_side(geom, n_side)
        except Exception as exc:  # noqa: BLE001 -- keep earlier points on any failure
            print(f"  n_side={n_side}: FAILED ({type(exc).__name__}: {exc}); stopping.", flush=True)
            break
        points[n_side] = (e1, e2)
        print(f"  n_side={n_side}: iterative E1={e1:.2f} E2={e2:.3f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        _refit_and_persist(points)

    print(f"\nWrote {OUT_JSON} and {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
