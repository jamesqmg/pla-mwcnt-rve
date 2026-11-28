"""Crisp the wavy-E1 extrapolation (sec 17): re-run the convergence sweep with a
finer voxelizer supersample so the geometry-quantization wobble (the 40==48 flat
spot that destabilized the power-law fit at supersample=2) is damped, and the
Richardson extrapolation of E1_inf becomes identifiable.

Only the per-voxel fiber-fraction sampling changes (supersample 2 -> 4); the
solver, scheme (Willot), and geometry (seed 2026, w=0.2) are identical to sec 17.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_supersample
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry

DOMAIN, VF, W, N_WAVES, N_SAMPLES, AXIS = 12.0, 0.07, 0.2, 3, 40, 2
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
N_SIDES = [24, 32, 40, 48, 64]
SUPERSAMPLE = 4
ROOT = Path(__file__).parents[2]
OUT = ROOT / "results" / "rve_fft_supersample.json"


def _fit(ns, vals):
    h = 1.0 / np.asarray(ns, float)
    v = np.asarray(vals, float)
    def m(h, e, c, p):
        return e + c * h**p
    try:
        popt, _ = curve_fit(m, h, v, p0=[v.min(), v.max() - v.min(), 1.0],
                            bounds=([0, 0, 0.3], [np.inf, np.inf, 3.0]), maxfev=40000)
        e_free, p_free = float(popt[0]), float(popt[2])
    except Exception:
        e_free, p_free = float("nan"), float("nan")
    slope, intercept = np.polyfit(h, v, 1)
    return e_free, p_free, float(intercept)


def main() -> None:
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    print(f"geometry: {len(geom.fibers)} fibers; supersample={SUPERSAMPLE}", flush=True)
    pts: dict[int, dict] = {}
    for n in N_SIDES:
        t = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, n, MATRIX, FIBER, supersample=SUPERSAMPLE)
        C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                      max_iter=8000, scheme="willot")
        e1, e2 = engineering_constants(C, axial=AXIS)
        print(f"  n={n}: vf={vf:.4f} E1={e1:.3f} E2={e2:.3f}  [{time.time()-t:.0f}s]", flush=True)
        pts[n] = {"e1": float(e1), "e2": float(e2), "vf": float(vf)}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"supersample": SUPERSAMPLE, "points": {str(k): v for k, v in pts.items()}}, indent=2))

    ns = sorted(pts)
    e1s = [pts[n]["e1"] for n in ns]
    e2s = [pts[n]["e2"] for n in ns]
    e1_free, p1, e1_lin = _fit(ns, e1s)
    e2_free, p2, e2_lin = _fit(ns, e2s)
    print(f"\n  E1 seq {[round(x,2) for x in e1s]}  deltas {[round(e1s[i+1]-e1s[i],2) for i in range(len(e1s)-1)]}", flush=True)
    print(f"  E1_inf: free-p={e1_free:.2f} (p={p1:.2f})  linear={e1_lin:.2f}", flush=True)
    print(f"  E2 seq {[round(x,2) for x in e2s]}", flush=True)
    print(f"  E2_inf: free-p={e2_free:.2f} (p={p2:.2f})  linear={e2_lin:.2f}", flush=True)
    out = json.loads(OUT.read_text())
    out["richardson"] = {"e1_inf_free": e1_free, "e1_p": p1, "e1_inf_linear": e1_lin,
                         "e2_inf_free": e2_free, "e2_p": p2, "e2_inf_linear": e2_lin}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
