"""Larger Monte Carlo ensemble of wavy-fiber E1/E2 (w=0.2, n=40) for a proper
Catalanotti-style UQ distribution figure (the 6-seed run was a demo). Writes to a
SEPARATE json so it never clobbers rve_fft_ensemble.json (which Fig 7 reads).

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_mc_big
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
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
N_SIDE = 40
SEEDS = list(range(2026, 2050))   # 24 microstructure realizations
OUT = Path(__file__).parents[2] / "results" / "rve_fft_mc_ensemble.json"


def main() -> None:
    e1s, e2s, rows = [], [], []
    for seed in SEEDS:
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(seed),
            waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
        )
        t = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER)
        C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                      max_iter=8000, scheme="willot")
        e1, e2 = engineering_constants(C, axial=AXIS)
        e1s.append(float(e1))
        e2s.append(float(e2))
        rows.append({"seed": seed, "e1": float(e1), "e2": float(e2), "vf": float(vf)})
        print(f"seed={seed}: E1={e1:.3f} E2={e2:.3f}  nfib={len(geom.fibers)}  "
              f"[{time.time()-t:.0f}s]", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({
            "meta": {"w": W, "n_side": N_SIDE, "target_vf": VF, "scheme": "willot"},
            "realizations": rows,
            "e1_mean": float(np.mean(e1s)), "e1_std": float(np.std(e1s, ddof=1)) if len(e1s) > 1 else 0.0,
            "e2_mean": float(np.mean(e2s)), "e2_std": float(np.std(e2s, ddof=1)) if len(e2s) > 1 else 0.0,
        }, indent=2))
    print(f"\nensemble n={len(e1s)}: E1={np.mean(e1s):.2f}+-{np.std(e1s,ddof=1):.2f}, "
          f"E2={np.mean(e2s):.2f}+-{np.std(e2s,ddof=1):.2f}  ->  {OUT}", flush=True)


if __name__ == "__main__":
    main()
