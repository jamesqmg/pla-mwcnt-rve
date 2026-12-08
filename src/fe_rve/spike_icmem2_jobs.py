"""ICMEM completion round: job list and
one-solve worker.

One sampling rule everywhere: supersample 4. Why: on the baseline mesh series the supersample-4
values fall monotonically with a steady observed order (p about 1.8 over six grids), so a stated
extrapolation rule can be applied; the supersample-2 series is nearer the limit on coarse grids but
is flat between 40 and 48 voxels, which no fit follows. The 24 arrangements are also solved at
supersample 2 ("ens_s2"), to isolate the effect of axial_images from that of the sampling.

All cells use axial_images=True. Solver, tolerance and reference medium are those of the frozen
runs (Willot, tol 1e-4, max_iter 8000, mean-of-extremes reference).

    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_jobs list
    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_jobs run <job-id>
    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_jobs check       # geometry only, no solves
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.uq.rve_fft import full_stiffness_tensor_fft, lame_from_E_nu, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import (
    WavyFiber,
    WavyFiberGeometry,
    _fibers_overlap,
    contour_length,
    fiber_polyline,
    generate_wavy_fiber_geometry,
)

ROOT = Path(__file__).parents[2]
OUT_DIR = ROOT / "cache" / "icmem2"          # one file per solve; the collector builds results/
AXIS, DOMAIN, VF, N_SAMPLES = 2, 12.0, 0.07, 40
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
SUPERSAMPLE = 4
SOLVE = dict(tol=1e-4, max_iter=8000, scheme="willot")
H_SLAB = 4.0 / 13                                # voxel edge of the one-wavelength cells (B1)
ENSEMBLE_SEEDS = range(2026, 2050)
VF_MAP = (0.03, 0.045, 0.06, 0.075, 0.09, 0.105, 0.12)
W_MAP = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
COVS = (0.0, 0.15, 0.30, 0.45, 0.60)
DISP_W, DISP_SEEDS = 0.2, range(5000, 5024)


def fold_limit(wavelength: float, radius: float = 0.5) -> float:
    """Largest w whose minimum centreline radius, lambda / (4 pi^2 w), is not below d/2."""
    return wavelength / (4.0 * np.pi**2 * radius)


# ---------------------------------------------------------------- job list (priority order)

def jobs() -> list[dict]:
    out: list[dict] = []

    def add(family: str, key: str, **spec) -> None:
        out.append({"id": f"{family}__{key}", "family": family, **spec})

    cube = dict(kind="cube", domain=DOMAIN, w=0.2, n_waves=3, vf=VF, ss=SUPERSAMPLE)
    # A1
    for s in ENSEMBLE_SEEDS:
        add("ens", f"s{s}", **cube, seed=s, n=40)
    for n in (24, 32, 40, 48, 64, 80):
        add("mesh_base", f"s2026_n{n}", **cube, seed=2026, n=n)
    for w in (0.0, 0.1, 0.2, 0.3):
        add("wsweep", f"w{w}", **{**cube, "w": w}, seed=2026, n=40)
    for s in ENSEMBLE_SEEDS:
        add("ens_s2", f"s{s}", **{**cube, "ss": 2}, seed=s, n=40)
    for nw, s in itertools.product((1, 2, 4), (2026, 2027)):
        add("lambda", f"nw{nw}_s{s}", **{**cube, "n_waves": nw}, seed=s, n=40)
    add("lambda", "cell8", **{**cube, "domain": 8.0}, seed=2026, n=27)
    add("lambda", "cell16", **{**cube, "domain": 16.0}, seed=2026, n=53)
    for vf, w in itertools.product(VF_MAP, W_MAP):
        add("map", f"vf{vf}_w{w}", **{**cube, "vf": vf, "w": w}, seed=2026, n=36)
    # B1: one wavelength long; 12d across; random phase per tube (the generator draws it)
    for lod, w, s in itertools.product((4, 8, 12, 25, 50), (0.1, 0.2), (2026, 2027)):
        add("onewave", f"l{lod}_w{w}_s{s}", kind="onewave", lod=lod, w=w, seed=s, vf=VF, ss=SUPERSAMPLE)
    add("onewave", "l100_w0.1_s2026", kind="onewave", lod=100, w=0.1, seed=2026, vf=VF, ss=SUPERSAMPLE)
    # B3: Voigt (current) against Reuss mixing on the cut voxels
    for mix, n in itertools.product(("voigt", "reuss"), (40, 64)):
        add("mixing", f"{mix}_n{n}", **cube, seed=2026, n=n, mix=mix)
    # B2: one tube per periodic cell, four grids
    for n_ax in (13, 20, 26, 32):
        add("single", f"nax{n_ax}", kind="single", w=0.2, n_ax=n_ax, vf=VF, ss=SUPERSAMPLE)
    # A5
    for s, vf in itertools.product((2027, 2028, 2029), VF_MAP):
        add("vfseeds", f"s{s}_vf{vf}", **{**cube, "vf": vf}, seed=s, n=36)
    # A2: other points and other baseline arrangements
    points = {"w0.1_l4": (0.1, 3), "w0.3_l4": (0.3, 3), "w0.2_l3": (0.2, 4), "w0.2_l12": (0.2, 1)}
    for n in (24, 32, 40, 48, 64):
        for name, (w, nw) in points.items():
            add("mesh_pts", f"{name}_n{n}", **{**cube, "w": w, "n_waves": nw}, seed=2026, n=n, point=name)
        for s in (2027, 2028, 2029):
            add("mesh_pts", f"base_s{s}_n{n}", **cube, seed=s, n=n, point=f"base_s{s}")
    add("mesh_pts", "w0.2_l12_n80", **{**cube, "n_waves": 1}, seed=2026, n=80, point="w0.2_l12")
    # A4: paired dispersion
    for s, cov in itertools.product(DISP_SEEDS, COVS):
        add("disp", f"s{s}_cov{cov}", kind="disp", seed=s, cov=cov, n=40, ss=SUPERSAMPLE)
    for s, cov in itertools.product(DISP_SEEDS, (0.0, 0.60)):
        add("disp56", f"s{s}_cov{cov}", kind="disp", seed=s, cov=cov, n=56, ss=SUPERSAMPLE)
    # A1, last: the old dispersion family and its control (A4 replaces them; w not admissible)
    old = {**cube, "choices": [2, 3, 4], "n": 40}
    for cov, s in itertools.product((0.0, 0.15, 0.30, 0.45, 0.60), range(3101, 3113)):
        add("disp_old", f"cov{cov}_s{s}", **old, seed=s, cov=cov)
    return out


# ---------------------------------------------------------------- geometry

def cube_geometry(job: dict) -> WavyFiberGeometry:
    one = job["n_waves"] == 1  # one wave per cell: the generator must test the axial seam
    return generate_wavy_fiber_geometry(
        target_vf=job["vf"], domain_size=job["domain"], rng=np.random.default_rng(job["seed"]),
        waviness_ratio=job["w"], n_waves=job["n_waves"], n_samples=N_SAMPLES, axis=AXIS,
        waviness_cov=job.get("cov", 0.0),
        n_waves_choices=tuple(job["choices"]) if "choices" in job else None,
        axial_size=job["domain"] if one else None,
    )


def onewave_geometry(job: dict) -> tuple[WavyFiberGeometry, int, int]:
    n_ax = round(job["lod"] / H_SLAB)
    h = job["lod"] / n_ax
    n_xy = round(DOMAIN / h)
    geom = generate_wavy_fiber_geometry(
        target_vf=job["vf"], domain_size=n_xy * h, rng=np.random.default_rng(job["seed"]),
        waviness_ratio=job["w"], n_waves=1, n_samples=n_ax, axis=AXIS, axial_size=float(job["lod"]))
    return geom, n_xy, n_ax


def single_geometry(job: dict) -> tuple[WavyFiberGeometry, int, int]:
    """One tube per periodic square cell, one wavelength (4d) long, waving along x."""
    n_ax, length = job["n_ax"], 4.0
    h = length / n_ax
    fib = WavyFiber(base_center=np.zeros(2), wave_dir=np.array([1.0, 0.0]), phase=0.0,
                    amplitude=job["w"] * length, wavelength=length, axis=AXIS, radius=0.5)
    l_c = contour_length(fib, length, n_ax)
    n_xy = round(np.sqrt(np.pi * 0.25 * l_c / (length * job["vf"])) / h)
    side = n_xy * h
    fib = WavyFiber(**{**fib.__dict__, "base_center": np.array([side / 2, side / 2])})
    geom = WavyFiberGeometry(
        domain_size=side, fibers=(fib,), axis=AXIS, radius=0.5, waviness_ratio=job["w"], n_waves=1,
        n_samples=n_ax, target_vf=job["vf"], achieved_vf=np.pi * 0.25 * l_c / (side**2 * length),
        axial_size=length)
    return geom, n_xy, n_ax


def dispersion_geometries(seed: int) -> dict[float, WavyFiberGeometry]:
    """Paired cells: one wave per 12d cell (lambda/d = 12, nothing folds below w = 0.61); each tube
    keeps its position, phase, direction and standard-normal draw at every CoV. Waviness is
    lognormal with mean 0.2; a draw that would fold at any level is redrawn. A position is accepted
    only if it overlaps nothing at any of the five levels."""
    rng = np.random.default_rng(seed)
    length, limit = DOMAIN, fold_limit(DOMAIN)

    def w_of(z: float, cov: float) -> float:
        var = np.log(1.0 + cov**2)
        return float(np.exp(np.log(DISP_W) - var / 2 + np.sqrt(var) * z))

    def make(base, angle, phase, w) -> WavyFiber:
        return WavyFiber(base_center=base, wave_dir=np.array([np.cos(angle), np.sin(angle)]),
                         phase=phase, amplitude=w * length, wavelength=length, axis=AXIS, radius=0.5)

    l_c = contour_length(make(np.zeros(2), 0.0, 0.0, DISP_W), length, N_SAMPLES)
    n_tubes = round(VF * DOMAIN**3 / (np.pi * 0.25 * l_c))
    band = int(np.ceil(1.0 / (length / N_SAMPLES))) + 1
    draws = []
    while len(draws) < n_tubes:
        z = float(rng.standard_normal())
        if all(w_of(z, c) <= limit for c in COVS):
            draws.append(z)
    placed: dict[float, list] = {c: [] for c in COVS}
    for z in draws:
        for _ in range(20000):
            base = rng.uniform(0.0, DOMAIN, size=2)
            angle, phase = rng.uniform(0.0, 2.0 * np.pi, size=2)
            cand = {c: make(base, angle, phase, w_of(z, c)) for c in COVS}
            polys = {c: fiber_polyline(f, length, N_SAMPLES) for c, f in cand.items()}
            if not any(_fibers_overlap(q, polys[c], DOMAIN, [0, 1], 0.5, band, length)
                       for c in COVS for _, q in placed[c]):
                for c in COVS:
                    placed[c].append((cand[c], polys[c]))
                break
        else:
            raise RuntimeError(f"seed {seed}: could not place tube")
    out = {}
    for c in COVS:
        fibres = tuple(f for f, _ in placed[c])
        vf = sum(np.pi * 0.25 * contour_length(f, length, N_SAMPLES) for f in fibres) / DOMAIN**3
        out[c] = WavyFiberGeometry(
            domain_size=DOMAIN, fibers=fibres, axis=AXIS, radius=0.5, waviness_ratio=DISP_W,
            n_waves=1, n_samples=N_SAMPLES, target_vf=VF, achieved_vf=vf, axial_size=length)
    return out


def build(job: dict) -> tuple[WavyFiberGeometry, int, int, float]:
    """(geometry, voxels across, voxels along, axial cell length)."""
    if job["kind"] == "cube":
        return cube_geometry(job), job["n"], job["n"], job["domain"]
    if job["kind"] == "disp":
        return dispersion_geometries(job["seed"])[job["cov"]], job["n"], job["n"], DOMAIN
    geom, n_xy, n_ax = onewave_geometry(job) if job["kind"] == "onewave" else single_geometry(job)
    return geom, n_xy, n_ax, geom.axial_length


# ---------------------------------------------------------------- one solve

def reuss_fields(mu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-mix the cut voxels harmonically (bulk and shear), recovering phi from the Voigt field."""
    (lm, mm), (lf, mf) = lame_from_E_nu(*MATRIX), lame_from_E_nu(*FIBER)
    phi = np.clip((mu - mm) / (mf - mm), 0.0, 1.0)
    k = 1.0 / ((1 - phi) / (lm + 2 * mm / 3) + phi / (lf + 2 * mf / 3))
    g = 1.0 / ((1 - phi) / mm + phi / mf)
    return k - 2 * g / 3, g


def run(job_id: str) -> None:
    job = next(j for j in jobs() if j["id"] == job_id)
    started = time.time()
    geom, n_xy, n_ax, length = build(job)
    slab = geom.axial_size is not None and n_ax != n_xy
    lam, mu, vf = voxelize_wavy_fibers(
        geom, n_xy, MATRIX, FIBER, supersample=job["ss"],
        n_axial=n_ax if geom.axial_size is not None else None, axial_images=True)
    if job.get("mix") == "reuss":
        lam, mu = reuss_fields(mu)
    t_vox = time.time() - started
    C, infos = full_stiffness_tensor_fft(lam, mu, domain_size=geom.domain_size, return_info=True, **SOLVE)
    e1, e2 = engineering_constants(C, axial=AXIS)
    ws = [f.amplitude / f.wavelength for f in geom.fibers]
    folded = [w > fold_limit(f.wavelength, f.radius) for w, f in zip(ws, geom.fibers)]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    row = {
        **job, "e1": float(e1), "e2": float(e2), "C": C.tolist(), "vf_voxel": float(vf),
        "vf_geom": float(geom.achieved_vf), "n_tubes": len(geom.fibers),
        "grid": [n_xy, n_xy, n_ax] if slab else [n_xy] * 3, "cell_d": [geom.domain_size, length],
        "n_folded": int(sum(folded)), "w_tube_mean": float(np.mean(ws)), "w_tube_sd": float(np.std(ws)),
        "supersample": job["ss"], "axial_images": True, "commit": commit,
        "iterations": max(i["iterations"] for i in infos), "residual": max(i["error"] for i in infos),
        "converged": all(i["error"] < SOLVE["tol"] for i in infos),
        "seconds_voxel": round(t_vox, 1), "seconds": round(time.time() - started, 1),
    }
    path = OUT_DIR / f"{job_id}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=1))
    os.replace(tmp, path)
    print(f"{job_id}: E1={e1:.3f} E2={e2:.3f} Vf={vf:.4f} folded={sum(folded)}/{len(ws)} [{row['seconds']:.0f}s]", flush=True)


def check() -> None:
    """Build every geometry (no voxels, no solve) so a packing failure shows before the night."""
    seen: set = set()
    for job in jobs():
        key = json.dumps({k: v for k, v in job.items()
                          if k not in ("id", "family", "n", "ss", "mix", "point")}, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        t = time.time()
        try:
            geom = build(job)[0]
            print(f"ok   {job['id']}: {len(geom.fibers)} tubes  {time.time() - t:.1f}s", flush=True)
        except RuntimeError as err:
            print(f"FAIL {job['id']}: {str(err)[:100]}", flush=True)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2])
    elif cmd == "check":
        check()
    else:
        for j in jobs():
            print(j["id"])
