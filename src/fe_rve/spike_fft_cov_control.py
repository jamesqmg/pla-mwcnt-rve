"""The missing control for the waviness-dispersion sweep: CoV = 0 on the dispersed design.

The dispersed ensembles (spike_fft_waviness_dispersion.py, spike_fft_cov_sweep.py) draw each
fiber's wave count from (2, 3, 4) on seeds 3101-3112. The baseline they were compared with
(spike_fft_mc_big.py) fixes the wave count at 3 on seeds 2026-2049. So the reported "shift
against fixed w" changes three things at once: the waviness spread, the wave-count mix and
the seed set. Flagged 2026-10-06.

This run holds the wave-count mix and the seeds and sets waviness_cov = 0, which leaves the
waviness spread as the only difference from the dispersed ensembles. Every other setting is
imported from spike_fft_cov_sweep so the two cannot drift apart.

Twelve solves at about 178 s each. Progress is written after every solve and completed
seeds are skipped. Writes its own file; the frozen results are not touched.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_cov_control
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
    AXIS, DOMAIN, FIBER, MATRIX, N_SAMPLES, N_SIDE, N_WAVES, N_WAVES_CHOICES, SEEDS, VF, W,
)

OUT = Path(__file__).parents[2] / "results" / "rve_fft_cov_control.json"


def _write(rows: list[dict]) -> None:
    e1 = np.array([r["e1"] for r in rows])
    OUT.write_text(json.dumps({
        "meta": {
            "waviness_cov": 0.0, "w_nominal": W, "n_side": N_SIDE, "target_vf": VF,
            "scheme": "willot", "n_waves_choices": list(N_WAVES_CHOICES), "seeds": SEEDS,
            "note": "control for rve_fft_cov_sweep.json: same wave-count mix and seeds, no "
                    "waviness spread",
        },
        "realizations": rows,
        "summary": {"n": int(e1.size), "e1_mean": float(e1.mean()),
                    "e1_std": float(e1.std(ddof=1)) if e1.size > 1 else 0.0},
    }, indent=2))


def main() -> None:
    rows: list[dict] = json.loads(OUT.read_text())["realizations"] if OUT.exists() else []
    done = {r["seed"] for r in rows}
    todo = [s for s in SEEDS if s not in done]
    print(f"{len(done)} solved, {len(todo)} to go (~{len(todo) * 178 / 60:.0f} min)", flush=True)

    for seed in todo:
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(seed),
            waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
            waviness_cov=0.0, n_waves_choices=N_WAVES_CHOICES,
        )
        t = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER)
        C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                      max_iter=8000, scheme="willot")
        e1, e2 = engineering_constants(C, axial=AXIS)
        counts = np.bincount([round(DOMAIN / f.wavelength) for f in geom.fibers], minlength=5)
        rows.append({"seed": seed, "e1": float(e1), "e2": float(e2), "vf": float(vf),
                     "n_fibers": len(geom.fibers),
                     "n_waves_counts": {str(k): int(counts[k]) for k in N_WAVES_CHOICES}})
        _write(rows)
        print(f"seed={seed}: E1={e1:.3f} E2={e2:.3f}  [{time.time() - t:.0f}s]", flush=True)

    s = json.loads(OUT.read_text())["summary"]
    print(f"\ndone -> {OUT}\n  cov=0.00 (mixed waves): n={s['n']}  "
          f"E1={s['e1_mean']:.3f} +- {s['e1_std']:.3f}", flush=True)


if __name__ == "__main__":
    main()
