"""Follow-ups to the Kanit RVE-size study (25 Nov 2026): the slab study that measures the
size that actually matters, a check that the slab is the same medium as the cube, and a
finer-mesh look at the stiff tail of the old cube runs.

Same physics as spike_kanit_size.py (w = 0.2, lambda = 4d, Vf 0.07, Willot FFT, supersample 2,
tol 1e-4). Results go to NEW files; the checked 28-solve result in results/rve_kanit_size.json
is never rewritten. Every mode resumes: a stored (or failed) seed is skipped.

    PYTHONPATH=. python -m src.fe_rve.spike_kanit_followup slab-check   # must pass before slab
    PYTHONPATH=. python -m src.fe_rve.spike_kanit_followup slab         # the slab study
    PYTHONPATH=. python -m src.fe_rve.spike_kanit_followup tail         # stiff vs bulk seeds, finer mesh

Why slabs: every cell is exactly periodic along the tubes with period 4d, so a cube of edge L
is L/4 copies of an L x L x 4d slab and the randomness is in the cross-section. The slab study
varies the width of that cross-section (the fibre count) at one voxel edge, 4/13 d.

Widths 39, 53, 78 and 103 voxels (12.0, 16.3, 24.0, 31.7 d) hold 10, 18, 39 and 68 fibres at a
voxel Vf within 0.0001 of 0.07 for the last three; width 39 is the frozen 12d cross-section,
and seeds 2026 to 2049 reproduce the 24 frozen fibre sets. Each width has its own seed block,
because a shared seed would give every width the same first fibres. The analysis is fixed in
docs/slab-analysis-plan.md before the slab runs.
Review and fixes: an independent review of 26 Nov 2026 (see the note).
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.fe_rve.spike_kanit_size import AXIS, MATRIX, FIBER, SAMPLES_PER_WAVE, VF, W, WAVELENGTH
from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_geometry import closest_points_segment_segment
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import fiber_polyline, generate_wavy_fiber_geometry

RESULTS = Path(__file__).parents[2] / "results"
TAIL_PLAN = {12: (2030, 2040, 2044, 2032), 8: (3007, 3000)}      # two stiff and two bulk 12d; one each at 8d
TAIL_N = {12: 56, 8: 40}                                         # finer than the n = 40 and n = 27 of the study
H_SLAB = WAVELENGTH / 13                                         # voxel edge, 13 voxels per wave
# voxels across -> (first seed, number of seeds); disjoint seed blocks, width 39 = frozen seeds 2026..
SLAB_PLAN = {39: (2026, 30), 53: (6000, 20), 78: (7000, 16), 103: (8000, 12)}
SLAB_SAMPLES = 13                                                # polyline segments per wave, one per voxel layer
SOLVE = dict(tol=1e-4, max_iter=8000, scheme="willot")


def _load(path: Path, meta: dict) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"meta": meta, "cells": {}}


def _save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)                    # a kill mid-write cannot leave a half file


def _solve(lam: np.ndarray, mu: np.ndarray, length: float) -> dict:
    C, infos = full_stiffness_tensor_fft(lam, mu, domain_size=length, return_info=True, **SOLVE)
    e1, e2 = engineering_constants(C, axial=AXIS)
    return {"e1": float(e1), "e2": float(e2), "iter_max": max(i["iterations"] for i in infos),
            "resid_max": max(i["error"] for i in infos), "converged": all(i["error"] < SOLVE["tol"] for i in infos)}


def _record(path: Path, data: dict, key: str, row: dict, started: float) -> None:
    row["seconds"] = round(time.time() - started, 1)
    data["cells"].setdefault(key, []).append(row)
    _save(path, data)
    print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


def _done(data: dict, key: str) -> set[int]:
    return {r["seed"] for r in data["cells"].get(key, [])}


def _cube(edge: int, seed: int, n_samples: int, n_waves: int):
    return generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=float(edge), rng=np.random.default_rng(seed),
        waviness_ratio=W, n_waves=n_waves, n_samples=n_samples, axis=AXIS)


def min_fibre_gap(geom) -> float:
    """Smallest surface-to-surface gap between two different tubes (diameters), transverse images included."""
    polys = [fiber_polyline(f, geom.axial_length, geom.n_samples) for f in geom.fibers]
    ta = [a for a in range(3) if a != geom.axis]
    band = int(np.ceil(2 * geom.radius / (geom.axial_length / geom.n_samples))) + 1
    best = np.inf
    for p, q in itertools.combinations(polys, 2):
        for su, sv in itertools.product((-1, 0, 1), repeat=2):
            qs = q.copy()
            qs[:, ta[0]] += su * geom.domain_size
            qs[:, ta[1]] += sv * geom.domain_size
            for k in range(len(p) - 1):
                for m in range(max(0, k - band), min(len(qs) - 1, k + band + 1)):
                    best = min(best, closest_points_segment_segment(p[k], p[k + 1], qs[m], qs[m + 1]))
    return float(best - 2 * geom.radius)


def run_tail() -> None:
    """Old cube path on purpose (no axial images): the stored n = 40 and n = 27 values it is compared with used it."""
    path = RESULTS / "rve_kanit_tail.json"
    data = _load(path, {"note": "same fibres as the study, finer mesh, cube path without axial images"})
    for edge, seeds in TAIL_PLAN.items():
        n_waves = round(edge / WAVELENGTH)
        n_samples = round(SAMPLES_PER_WAVE * n_waves)
        n = TAIL_N[edge]
        for seed in seeds:
            key = f"{edge}d_n{n}"
            if seed in _done(data, key):
                continue
            t = time.time()
            geom = _cube(edge, seed, n_samples, n_waves)
            lam, mu, vf = voxelize_wavy_fibers(geom, n, MATRIX, FIBER)
            row = {"seed": seed, "n_side": n, "vf": float(vf), "min_gap_d": min_fibre_gap(geom), **_solve(lam, mu, float(edge))}
            _record(path, data, key, row, t)


def one_slab(n_xy: int, seed: int) -> dict:
    width = n_xy * H_SLAB
    geom = generate_wavy_fiber_geometry(
        target_vf=VF, domain_size=width, rng=np.random.default_rng(seed), waviness_ratio=W,
        n_waves=1, n_samples=SLAB_SAMPLES, axis=AXIS, axial_size=WAVELENGTH)
    lam, mu, vf = voxelize_wavy_fibers(geom, n_xy, MATRIX, FIBER, n_axial=13, axial_images=True)
    return {"seed": seed, "n_xy": n_xy, "width_d": width, "n_fibres": len(geom.fibers), "vf": float(vf),
            **_solve(lam, mu, width)}


def run_slab_check() -> None:
    """Frozen seed 2026 as a 3-wave cube and as a one-wave slab on the same fibres and voxels. The
    voxel fields must be identical and E1 equal to solver round-off, or the slab reduction is wrong
    and the study must not run. Also stores the cube WITHOUT axial images: the offset of the old cube
    path at 12d (the seam artefact)."""
    seed, n = 2026, 39                                   # 12 / 39 = 4 / 13: the cube has 13 voxels per wave
    cube = _cube(12, seed, n_samples=39, n_waves=3)
    slab = replace(cube, axial_size=WAVELENGTH, n_waves=1, n_samples=SLAB_SAMPLES)
    lam_c, mu_c, vf_c = voxelize_wavy_fibers(cube, n, MATRIX, FIBER, axial_images=True)
    lam_s, mu_s, vf_s = voxelize_wavy_fibers(slab, n, MATRIX, FIBER, n_axial=13, axial_images=True)
    lam_o, mu_o, vf_o = voxelize_wavy_fibers(cube, n, MATRIX, FIBER)             # old path, no images
    same_field = bool(np.array_equal(np.tile(mu_s, (1, 1, 3)), mu_c) and np.array_equal(np.tile(lam_s, (1, 1, 3)), lam_c))
    cube_img, slab_img, cube_old = (_solve(lam_c, mu_c, 12.0), _solve(lam_s, mu_s, 12.0), _solve(lam_o, mu_o, 12.0))
    rel = abs(cube_img["e1"] - slab_img["e1"]) / cube_img["e1"]
    out = {"seed": seed, "n": n, "voxel_fields_identical": same_field, "e1_cube_images": cube_img["e1"],
           "e1_slab": slab_img["e1"], "rel_diff": rel, "e1_cube_no_images": cube_old["e1"],
           "seam_offset_gpa": cube_img["e1"] - cube_old["e1"], "vf_cube_images": float(vf_c),
           "vf_slab": float(vf_s), "vf_cube_no_images": float(vf_o), "passes": same_field and rel < 1e-8}
    (RESULTS / "rve_kanit_slab_check.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)
    if not out["passes"]:
        raise SystemExit("slab check failed: do not run the slab study")


def run_slab() -> None:
    path = RESULTS / "rve_kanit_slab.json"
    data = _load(path, {"h": H_SLAB, "w": W, "target_vf": VF, "slab_thickness_d": WAVELENGTH,
                        "plan": {str(k): list(v) for k, v in SLAB_PLAN.items()}, "n_samples_per_wave": SLAB_SAMPLES})
    for n_xy, (seed0, count) in SLAB_PLAN.items():
        key = f"w{n_xy}"
        for seed in range(seed0, seed0 + count):
            if seed in _done(data, key):
                continue
            t = time.time()
            try:
                row = one_slab(n_xy, seed)
            except RuntimeError as err:                  # fibre placement infeasible for this seed: record and go on
                row = {"seed": seed, "n_xy": n_xy, "failed": str(err)[:160]}
            _record(path, data, key, row, t)


MODES = {"slab-check": run_slab_check, "slab": run_slab, "tail": run_tail}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(f"usage: {sys.argv[0]} {{{'|'.join(MODES)}}}")
    MODES[sys.argv[1]]()
