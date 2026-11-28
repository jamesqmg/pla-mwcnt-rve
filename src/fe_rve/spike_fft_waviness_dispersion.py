"""Per-fiber waviness-dispersion sensitivity study.

Every existing wavy-fiber result (RESULTS-FROZEN.md Section 4, the N=24
seeds-2026-2049 ensemble) uses ONE shared amplitude and wavelength for every
fiber in the cell -- only placement, phase, and oscillation plane are
randomized per fiber. Real CNT tortuosity varies fiber to fiber. This spike
answers: does dispersing waviness across fibers move E1 outside the ensemble
spread already measured for the fixed-w model?

Settings are mirrored EXACTLY from spike_fft_mc_big.py (target_vf=0.07,
domain_size=12.0, w=0.2, n_waves=3, n_side=40, willot scheme) so the two
ensembles are like-for-like. The only difference is `waviness_cov` and
`n_waves_choices`, which disperse each fiber's waviness ratio and axial
periodicity around those same nominal values (see rve_wavy_geometry.py).

Parameter choices:
  waviness_cov=0.30 -- moderate per-fiber CoV on the waviness ratio. At
    nominal w=0.2 this gives a per-fiber std of 0.06, so the ratio stays
    comfortably positive (mean/std = 3.33); only a vanishing left tail needs
    the non-negativity clamp. Large enough to be a real sensitivity probe,
    not a token perturbation.
  n_waves_choices=(2, 3, 4) -- centered on the frozen nominal n_waves=3, one
    step either side (wavelengths 6, 4, 3 diameters at domain=12). Every
    choice is an integer divisor of the axial periodic boundary, so every
    fiber remains exactly periodic -- the hard constraint from
    rve_wavy_geometry.py. This mixes tortuosity *length scale*, not just
    amplitude, which is closer to how real CNT waviness varies.

Seeds 3101-3112 (12 realizations) -- deliberately outside the frozen
ensemble's 2026-2049 range so no seed is shared with the baseline.

Writes results/rve_fft_waviness_dispersion.json. Does NOT touch
results/rve_fft_mc_ensemble.json (the frozen baseline).

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_waviness_dispersion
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
WAVINESS_COV = 0.30
N_WAVES_CHOICES = (2, 3, 4)
SEEDS = list(range(3101, 3113))  # 12 microstructure realizations, no overlap with 2026-2049
OUT = Path(__file__).parents[2] / "results" / "rve_fft_waviness_dispersion.json"


def main() -> None:
    rows = []
    if OUT.exists():
        rows = json.loads(OUT.read_text())["realizations"]
    done_seeds = {r["seed"] for r in rows}
    e1s = [r["e1"] for r in rows]
    e2s = [r["e2"] for r in rows]

    for seed in SEEDS:
        if seed in done_seeds:
            print(f"seed={seed}: already done, skipping", flush=True)
            continue
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(seed),
            waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
            waviness_cov=WAVINESS_COV, n_waves_choices=N_WAVES_CHOICES,
        )
        per_fiber_w = np.array([f.amplitude / f.wavelength for f in geom.fibers])

        t = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER)
        C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                      max_iter=8000, scheme="willot")
        e1, e2 = engineering_constants(C, axial=AXIS)
        e1s.append(float(e1))
        e2s.append(float(e2))
        rows.append({
            "seed": seed,
            "e1": float(e1),
            "e2": float(e2),
            "vf": float(vf),
            "n_fibers": len(geom.fibers),
            "waviness_mean": float(per_fiber_w.mean()),
            "waviness_std": float(per_fiber_w.std(ddof=1)) if len(per_fiber_w) > 1 else 0.0,
        })
        print(f"seed={seed}: E1={e1:.3f} E2={e2:.3f}  nfib={len(geom.fibers)}  "
              f"w_mean={per_fiber_w.mean():.3f} w_std={per_fiber_w.std():.3f}  "
              f"[{time.time()-t:.0f}s]", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({
            "meta": {
                "w_nominal": W, "n_waves_nominal": N_WAVES, "n_side": N_SIDE,
                "target_vf": VF, "scheme": "willot",
                "waviness_cov": WAVINESS_COV, "n_waves_choices": list(N_WAVES_CHOICES),
            },
            "realizations": rows,
            "e1_mean": float(np.mean(e1s)), "e1_std": float(np.std(e1s, ddof=1)) if len(e1s) > 1 else 0.0,
            "e2_mean": float(np.mean(e2s)), "e2_std": float(np.std(e2s, ddof=1)) if len(e2s) > 1 else 0.0,
        }, indent=2))
    print(f"\nensemble n={len(e1s)}: E1={np.mean(e1s):.2f}+-{np.std(e1s,ddof=1):.2f}, "
          f"E2={np.mean(e2s):.2f}+-{np.std(e2s,ddof=1):.2f}  ->  {OUT}", flush=True)


if __name__ == "__main__":
    main()
