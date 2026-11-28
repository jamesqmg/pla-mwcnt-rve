"""Kanit-style RVE-size study on our own cells (an adviser's question of 26 Oct 2026).

Same physics as the frozen 12d ensemble (results/rve_fft_mc_ensemble.json): w = 0.2,
lambda = 4d (one wave per 4d of length), Vf 0.07, Willot FFT, supersample 2, h = 0.3.
Only the cell edge changes: 8d (n = 27, 2 waves) and 16d (n = 53, 4 waves). Samples per
fibre scale with the length so the polyline resolution per wave stays the same as at 12d.

Writes E1, E2 and Vf per seed to results/rve_kanit_size.json after every seed, and skips
seeds already stored, so an interrupted run resumes.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_kanit_size [8 16]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry

VF, W, AXIS = 0.07, 0.2, 2
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
H = 0.3                      # voxel edge in tube diameters, as at 12d / n = 40
WAVELENGTH = 4.0             # in tube diameters
SAMPLES_PER_WAVE = 40 / 3    # the frozen 12d cell: 40 samples over 3 waves
# edge (in d) -> number of seeds
PLAN = {8: 16, 16: 12}
SEED0 = 3000                 # disjoint from the frozen 2026..2049
OUT = Path(__file__).parents[2] / "results" / "rve_kanit_size.json"


def load() -> dict:
    if OUT.exists():
        return json.loads(OUT.read_text())
    return {
        "meta": {"w": W, "target_vf": VF, "h": H, "wavelength": WAVELENGTH,
                 "scheme": "willot", "supersample": 2, "tol": 1e-4,
                 "frozen_12d": "results/rve_fft_mc_ensemble.json"},
        "cells": {},
    }


def one_seed(edge: int, seed: int) -> dict:
    n_side = round(edge / H)
    n_waves = round(edge / WAVELENGTH)
    n_samples = round(SAMPLES_PER_WAVE * n_waves)
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=float(edge), rng=np.random.default_rng(seed),
        waviness_ratio=W, n_waves=n_waves, n_samples=n_samples, axis=AXIS,
    )
    lam, mu, vf = voxelize_wavy_fibers(geom, n_side, MATRIX, FIBER)
    C = full_stiffness_tensor_fft(lam, mu, domain_size=float(edge), tol=1e-4,
                                  max_iter=8000, scheme="willot")
    e1, e2 = engineering_constants(C, axial=AXIS)
    return {"seed": seed, "n_side": n_side, "n_waves": n_waves, "n_fibres": len(geom.fibers),
            "e1": float(e1), "e2": float(e2), "vf": float(vf)}


def main(edges: list[int]) -> None:
    data = load()
    for edge in edges:
        rows = data["cells"].setdefault(f"{edge}d", [])
        done = {r["seed"] for r in rows}
        for seed in range(SEED0, SEED0 + PLAN[edge]):
            if seed in done:
                continue
            t = time.time()
            row = one_seed(edge, seed)
            row["seconds"] = round(time.time() - t, 1)
            rows.append(row)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(data, indent=2))
            print(f"{edge}d seed={seed}: E1={row['e1']:.3f} E2={row['e2']:.3f} "
                  f"Vf={row['vf']:.4f} nfib={row['n_fibres']} [{row['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or sorted(PLAN))
