"""Does the knockdown at fixed w depend on the wavelength-to-diameter ratio?

Every frozen wavy result uses three waves in a cell of 12 with a fiber diameter of 1, so
lambda/d = 4. The benchmark it is compared with, Bradshaw et al. 2003, uses lambda/d = 100.
The first RVE-size study already showed, by accident, that E1 at w = 0.2 moves with the
wavelength (23.4, 13.5, 9.3 GPa at lambda = 2.67, 4, 5.33; results/rve_fft_rigor.json), and
the session notes list this sweep as never run. It decides whether the Bradshaw match is
like-for-like, and it is the control the dispersed-wave-count ensembles need.

Here w = 0.2 and the cell are held fixed and only the wave count changes: 1, 2 and 4 waves,
giving lambda/d = 12, 6 and 3. Three waves (lambda/d = 4) is the frozen N = 24 ensemble and
is not re-run. More than four waves is left out on purpose: at 40 voxels a side a fifth wave
would span under eight voxels, which is too coarse to trust.

Settings are imported from spike_fft_cov_sweep, which mirrors the frozen ensemble. Two seeds
per wave count (2026 and 2027, the first two of the frozen ensemble). Progress is written
after every solve; completed pairs are skipped.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_wavelength_sweep
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry
from src.fe_rve.spike_fft_cov_sweep import (
    AXIS, DOMAIN, FIBER, MATRIX, N_SAMPLES, N_SIDE, VF, W,
)

N_WAVES_VALUES = (1, 2, 4)      # 3 is the frozen ensemble; see module docstring
SEEDS = (2026, 2027)
DIAMETER = 1.0                  # generate_wavy_fiber_geometry default radius 0.5
OUT = Path(__file__).parents[2] / "results" / "rve_fft_wavelength_sweep.json"


def _write(rows: list[dict]) -> None:
    OUT.write_text(json.dumps({
        "meta": {"w": W, "n_side": N_SIDE, "target_vf": VF, "domain": DOMAIN,
                 "diameter": DIAMETER, "scheme": "willot", "seeds": list(SEEDS),
                 "note": "n_waves = 3 is results/rve_fft_mc_ensemble.json, same settings"},
        "realizations": rows,
    }, indent=2))


def main() -> None:
    rows: list[dict] = json.loads(OUT.read_text())["realizations"] if OUT.exists() else []
    done = {(r["n_waves"], r["seed"]) for r in rows}
    todo = [(nw, s) for s in SEEDS for nw in N_WAVES_VALUES if (nw, s) not in done]
    print(f"{len(done)} solved, {len(todo)} to go (~{len(todo) * 178 / 60:.0f} min)", flush=True)

    for n_waves, seed in todo:
        try:
            geom = generate_wavy_fiber_geometry(
                target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(seed),
                waviness_ratio=W, n_waves=n_waves, n_samples=N_SAMPLES, axis=AXIS,
            )
        except RuntimeError as err:
            print(f"n_waves={n_waves} seed={seed}: packing failed, skipped ({err})", flush=True)
            continue
        t = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER)
        C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                      max_iter=8000, scheme="willot")
        e1, e2 = engineering_constants(C, axial=AXIS)
        rows.append({"n_waves": n_waves, "lambda_over_d": DOMAIN / n_waves / DIAMETER,
                     "seed": seed, "e1": float(e1), "e2": float(e2), "vf": float(vf),
                     "n_fibers": len(geom.fibers)})
        _write(rows)
        print(f"n_waves={n_waves} (lambda/d={DOMAIN / n_waves / DIAMETER:.1f}) seed={seed}: "
              f"E1={e1:.3f} E2={e2:.3f} vf={vf:.4f}  [{time.time() - t:.0f}s]", flush=True)

    print(f"\ndone -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
