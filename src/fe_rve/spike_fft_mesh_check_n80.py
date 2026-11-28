"""One finer mesh for the wavy-E1 convergence series: n = 80, as a check on the limit.

The five-mesh series (spike_fft_supersample.py, n = 24 to 64) gives 12.33 GPa with the
order free (p = 1.84) and 10.05 GPa with the order fixed at one. Schneider 2023 proves
first order for this discretization. This solve is the sixth point: the two fits predict
different values at n = 80, so it says which one the series is following.

Same geometry, operator, tolerance and supersample as the series. Written to its own file
so the frozen results/rve_fft_supersample.json is not touched.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_mesh_check_n80
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry
from src.fe_rve.spike_fft_supersample import (
    AXIS, DOMAIN, FIBER, MATRIX, N_SAMPLES, N_WAVES, SUPERSAMPLE, VF, W,
)

N_SIDE = 80
ROOT = Path(__file__).parents[2]
OUT = ROOT / "results" / "rve_fft_supersample_n80.json"


def main() -> None:
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
        waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
    )
    start = time.time()
    lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER, supersample=SUPERSAMPLE)
    stiffness = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                          max_iter=8000, scheme="willot")
    e1, e2 = engineering_constants(stiffness, axial=AXIS)
    seconds = time.time() - start
    print(f"n={N_SIDE}: vf={vf:.4f} E1={e1:.3f} E2={e2:.3f}  [{seconds:.0f}s]", flush=True)
    OUT.write_text(json.dumps({"supersample": SUPERSAMPLE, "n": N_SIDE, "e1": float(e1),
                               "e2": float(e2), "vf": float(vf), "seconds": seconds}, indent=2))
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
