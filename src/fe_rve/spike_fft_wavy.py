"""FFT homogenization of the wavy-fiber RVE -- the sanctioned reopen of the
wavy-absolute-E1 question (fe-rve-asset-inventory.md sec 14 REVISIT-IF).

Voxel-FE (composite, CG+AMG, seed 2026, w=0.2, Vf~0.07) never pinned E1: the
sequence drifted 37.45/30.29/26.73/22.70/20.84/19.27/18.13 at n=16..40 with no
plateau, and Richardson E1_inf drifted UPWARD & unphysically (1.79->8.85). The
root cause was voxel staircase at the 330x contrast -- a discretization defect,
not a solver defect. This runs the SAME geometry through the spectral (FFT)
Moulinec-Suquet homogenizer with Willot's rotated-scheme Green operator, which
suppresses the interface ringing that both voxel-FE and continuous-operator FFT
suffer at sharp high-contrast interfaces. Question: does E1 now PLATEAU?

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_wavy
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry

DOMAIN, VF, W, N_WAVES, N_SAMPLES, AXIS = 12.0, 0.07, 0.2, 3, 40, 2
MATRIX = (3.023, 0.35)
FIBER = (1000.0, 0.2)
N_SIDES = [24, 32, 40, 48]
SCHEME, TOL, MAX_ITER = "willot", 1e-4, 4000

# Voxel-FE composite reference (same seed/geometry) -- the sequence that DRIFTED.
FE_REF = {24: (26.73, 5.357), 32: (20.84, 4.920), 40: (18.13, 4.639)}

ROOT = Path(__file__).parents[2]
OUT_JSON = ROOT / "results" / "rve_fft_wavy.json"


def main() -> None:
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    print(f"geometry: {len(geom.fibers)} fibers, est Vf={geom.achieved_vf:.3f}", flush=True)

    points: dict[int, dict] = {}
    for n in N_SIDES:
        t0 = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, n, MATRIX, FIBER)
        t_vox = time.time() - t0
        C = full_stiffness_tensor_fft(
            lam, mu, domain_size=DOMAIN, tol=TOL, max_iter=MAX_ITER, scheme=SCHEME,
        )
        e1, e2 = engineering_constants(C, axial=AXIS)
        dt = time.time() - t0
        fe = FE_REF.get(n)
        fe_str = f"  (voxel-FE: E1={fe[0]}, E2={fe[1]})" if fe else ""
        print(f"[n={n}] vf={vf:.3f}  E1={e1:.2f}  E2={e2:.2f} GPa  "
              f"[vox {t_vox:.0f}s, total {dt:.0f}s]{fe_str}", flush=True)

        points[n] = {"e1": float(e1), "e2": float(e2), "vf": float(vf), "seconds": dt}
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({
            "meta": {"scheme": SCHEME, "tol": TOL, "domain": DOMAIN, "w": W,
                     "target_vf": VF, "n_waves": N_WAVES, "seed": 2026,
                     "matrix": MATRIX, "fiber": FIBER},
            "fft_points": {str(k): v for k, v in points.items()},
            "voxel_fe_reference": {str(k): {"e1": v[0], "e2": v[1]} for k, v in FE_REF.items()},
        }, indent=2))

    ns = sorted(points)
    e1_seq = [points[n]["e1"] for n in ns]
    e2_seq = [points[n]["e2"] for n in ns]
    print("\n=== FFT (Willot) wavy sequence ===", flush=True)
    print(f"  n      = {ns}", flush=True)
    print(f"  E1 FFT = {[round(x, 2) for x in e1_seq]}", flush=True)
    print(f"  E2 FFT = {[round(x, 2) for x in e2_seq]}", flush=True)
    if len(e1_seq) >= 2:
        d1 = [round(e1_seq[i + 1] - e1_seq[i], 2) for i in range(len(e1_seq) - 1)]
        print(f"  E1 step-to-step deltas = {d1}  (voxel-FE never plateaued: "
              f"-5.9/-2.7 across n=24->32->40)", flush=True)
    print(f"\nWrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
