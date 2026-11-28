"""Sweep the per-fiber waviness CoV, to pin the one unjustified number in Section 6b.

`waviness_cov = 0.30` in spike_fft_waviness_dispersion.py was a judgement call with no
literature value behind it. RESULTS-FROZEN Section 6b flags it as an unpinned assumption
and names this sweep as the highest-value follow-up. The claim it supports -- that
dispersing waviness across fibers is a *variance* mechanism and not a bias on the mean --
should not hinge on which CoV was picked, and this run is what demonstrates that.

Every setting is mirrored EXACTLY from spike_fft_waviness_dispersion.py (target_vf=0.07,
domain_size=12.0, w=0.2, n_waves=3, n_side=40, willot, n_waves_choices=(2,3,4)) so all
ensembles are like-for-like. `waviness_cov` is the ONLY thing that varies.

Seeds are reused across CoV values on purpose (common random numbers): each ensemble
starts from the same 12 placement streams, so a shift between CoV values is attributable
to the CoV rather than to a different draw of microstructures. The streams still diverge
downstream -- cov > 0 pulls one extra normal per fiber -- so this is not a strict paired
test, only the closest available.

COV = 0.30 IS NOT RE-RUN. It already exists at these exact settings and these exact seeds
in results/rve_fft_waviness_dispersion.json; merge that file in at analysis time. Nothing
here writes to it, or to the frozen baseline results/rve_fft_mc_ensemble.json.

Roughly 178 s per solve (the FFT is ~174 s of it), so 36 solves is about 107 minutes.
Progress is written after EVERY solve and completed (cov, seed) pairs are skipped, so
killing this costs at most one solve.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_cov_sweep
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
N_WAVES_CHOICES = (2, 3, 4)
SEEDS = list(range(3101, 3113))  # the same 12 used at cov=0.30, deliberately
COV_VALUES = (0.15, 0.45, 0.60)  # 0.30 already solved; see module docstring
OUT = Path(__file__).parents[2] / "results" / "rve_fft_cov_sweep.json"


def _write(rows: list[dict]) -> None:
    by_cov = {}
    for cov in sorted({r["waviness_cov"] for r in rows}):
        e1 = np.array([r["e1"] for r in rows if r["waviness_cov"] == cov])
        by_cov[f"{cov:.2f}"] = {
            "n": int(e1.size),
            "e1_mean": float(e1.mean()),
            "e1_std": float(e1.std(ddof=1)) if e1.size > 1 else 0.0,
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "meta": {
            "w_nominal": W, "n_waves_nominal": N_WAVES, "n_side": N_SIDE,
            "target_vf": VF, "scheme": "willot",
            "n_waves_choices": list(N_WAVES_CHOICES),
            "cov_values": list(COV_VALUES), "seeds": SEEDS,
            "note": "cov=0.30 lives in rve_fft_waviness_dispersion.json, same settings/seeds",
        },
        "realizations": rows,
        "summary": by_cov,
    }, indent=2))


def main() -> None:
    rows: list[dict] = []
    if OUT.exists():
        rows = json.loads(OUT.read_text())["realizations"]
    done = {(r["waviness_cov"], r["seed"]) for r in rows}

    todo = [(cov, s) for cov in COV_VALUES for s in SEEDS if (cov, s) not in done]
    print(f"{len(done)} solved, {len(todo)} to go (~{len(todo) * 178 / 60:.0f} min)", flush=True)

    for cov, seed in todo:
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(seed),
            waviness_ratio=W, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
            waviness_cov=cov, n_waves_choices=N_WAVES_CHOICES,
        )
        per_fiber_w = np.array([f.amplitude / f.wavelength for f in geom.fibers])

        t = time.time()
        lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER)
        C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=1e-4,
                                      max_iter=8000, scheme="willot")
        e1, e2 = engineering_constants(C, axial=AXIS)

        rows.append({
            "waviness_cov": cov,
            "seed": seed,
            "e1": float(e1),
            "e2": float(e2),
            "vf": float(vf),
            "n_fibers": len(geom.fibers),
            "waviness_mean": float(per_fiber_w.mean()),
            "waviness_std": float(per_fiber_w.std(ddof=1)) if len(per_fiber_w) > 1 else 0.0,
        })
        _write(rows)  # after every solve: a kill costs one solve, not the run
        print(f"cov={cov:.2f} seed={seed}: E1={e1:.3f} E2={e2:.3f}  "
              f"w_mean={per_fiber_w.mean():.3f} w_std={per_fiber_w.std():.3f}  "
              f"[{time.time() - t:.0f}s]", flush=True)

    print(f"\ndone -> {OUT}", flush=True)
    for cov, st in json.loads(OUT.read_text())["summary"].items():
        print(f"  cov={cov}: n={st['n']}  E1={st['e1_mean']:.3f} +- {st['e1_std']:.3f}", flush=True)


if __name__ == "__main__":
    main()
