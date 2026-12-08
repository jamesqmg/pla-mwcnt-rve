"""ICMEM round 2: the realism build-up in our own
code (C4), and the fields handed to morphoGen for the same build-up (C1).

Each step adds one change to the one before, on the frozen 12d cube (w = 0.2, lambda/d = 4, seed 2026):

  R0  the frozen cell: sinusoidal, solid, isotropic tubes (E 1000 GPa, nu 0.2)
  R1  + irregular centrelines: periodic random slopes (Lorentzian, persistence lambda / 2 pi, no
      wavelength below lambda), each tube at the tortuosity of the w = 0.2 sinusoid, no folds
  R2  + hollow: inner diameter 5/8 of the outer (8 and 5 nm, Stein and Wardle 2016); wall E 1000 GPa;
      the lumen carries the matrix modulus (the convention of morphoGen's hollow fibres)
  R3  + transversely isotropic wall: E_L 1000 GPa, G_LT 3.1 GPa (Stein and Wardle 2016),
      E_T 30 GPa (radial modulus of MWCNTs above 5 nm radius, Palaci et al. 2005), nu_LT = nu_TT = 0.2
  R4  + soft interphase shell: 1 nm (0.125 d), E 0.5 E_m, nu 0.35 (assumed; no single cited value;
      R4s repeats it at E 0.1 E_m)
  R5  + orientation spread: a two-scale average of R4's tensor (collector; no solve)
  R1w side step (added 3 Dec): R1 with every mode at the baseline wavelength (lambda only), so the
      irregular shape is separated from the longer wavelengths R1 also brings in

Line-up cells (C2a, Handlin et al. 2013 / Stein and Wardle 2016): epoxy 3.1 GPa, nu 0.37, one wave per
12d cell (lambda/d = 12), w = 0.1, the highest volume fraction placeable up to 0.18, at R0 and at R4 (H0, H4;
sinusoids), and H5 (added 3 Dec): the R1 to R4 realism on a 12 x 12 x 24 d cell, random centrelines with
wavelengths 12 and 24 d at the tortuosity of the w = 0.1, lambda/d = 12 sinusoid, placed with the point-sampled
overlap test (gap at least 0.1 d wider than contact; the exact test on 36 d ran 4 h without placing the cell).

Settings: supersample 4, axial_images (every cell repeats its tubes across all six faces), Willot, tol 1e-4,
max_iter 8000 (as the other ICMEM runs). Reference medium: mean of extremes of the Lame fields when the field is
isotropic (as the frozen runs), the eigenvalue rule of rve_fft_aniso otherwise. Tangents are rounded to
whole degrees of the Bunge angles (phi1, Phi), so morphoGen gets exactly the same field.

    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_lanec list
    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_lanec run <job-id>

Measured-morphology line-up and calibration (added 3 Dec, after the build-up; ids <cell>_g<G_LT>_n<n>):
  M18  Handlin et al. 2013 at Vf 17.9% (measured Ex 6.43 GPa from their Table I): epoxy 3.07 GPa, nu 0.38 (Table I,
       Vf 0); w = 0.100 (Stein and Wardle 2016 Eq. 1 gives 0.107 +- 0.010 at 17.9%; 0.100 keeps the tubes unfolded);
       lambda = the maximum wall-to-wall inter-CNT spacing (Stein et al. 2015: 92 nm at 1%, scaled as
       d (c / sqrt(Vf) - 1), which gives Handlin's ~10 nm average at 20% from the 80 nm average at 1%): 15.6 nm,
       lambda/d = 1.95, taken as 2.0 (six waves in 12d); hollow 8/5 nm; transversely isotropic wall with G_LT given
       in the id; no interphase (none observed, Handlin et al.).
  M10  the same system at Vf 9.8% (measured Ex 4.65 GPa): w = 0.135, lambda = 23.9 nm, lambda/d = 3 (four waves).
  P    printed PLA (Patanwala et al. 2018, slope dE/dVf 51.6 GPa): PLA 3.023, Vf 0.07, lambda/d = 4, w = 0.065 (the
       planar-sinusoid waviness whose projected tangent spread matches their XRD, 0.053 to 0.081), hollow 8/5 nm.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_fft_aniso import (
    full_stiffness_tensor_fft_aniso,
    isotropic_voigt,
    lame_fields_to_voigt_field,
    transversely_isotropic_voigt,
)
from src.uq.rve_realistic_geometry import (
    TubeCell,
    VoxelPhases,
    _nearest_segment,
    _segments,
    cell_from_wavy,
    generate_random_tube_cell,
    stiffness_field,
    tortuosity,
    voxelize_tubes,
)
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import contour_length, generate_wavy_fiber_geometry, WavyFiber
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "cache" / "icmem2_lanec"
FIELDS = OUT / "fields"
AXIS, DOMAIN, VF, SEED, LAMBDA = 2, 12.0, 0.07, 2026, 4.0
SS = 4
SOLVE = dict(tol=1e-4, max_iter=8000, scheme="willot")
PLA = (3.023, 0.35)
EPOXY = (3.1, 0.37)                       # Handlin et al. 2013: neat epoxy about 3.1 GPa, nu about 0.37
TUBE_ISO = (1000.0, 0.2)
INNER = 0.5 * 5.0 / 8.0                   # Stein and Wardle 2016: 8 nm outer, 5 nm inner
WALL_TI = dict(e_l=1000.0, e_t=30.0, nu_lt=0.2, nu_tt=0.2, g_lt=3.1)
SHELL_T = 0.125                           # 1 nm on an 8 nm tube
SHELL_E = (0.5, 0.1)                      # fraction of the matrix modulus (R4, R4s)
GRIDS = (32, 40, 48)
EPOXY_H = (3.07, 0.38)                    # Handlin et al. 2013 Table I at Vf = 0 (Ex 3.07, nu_xy 0.38)
MEASURED = {"M18": dict(w=0.100, n_waves=6, vf=0.179, matrix=EPOXY_H, n_samples=120),
            "M10": dict(w=0.135, n_waves=4, vf=0.098, matrix=EPOXY_H, n_samples=120),
            "P": dict(w=0.065, n_waves=3, vf=0.07, matrix=PLA, n_samples=60),
            "Pl": dict(w=0.053, n_waves=3, vf=0.07, matrix=PLA, n_samples=60),     # XRD FWHM 22 deg
            "Ph": dict(w=0.081, n_waves=3, vf=0.07, matrix=PLA, n_samples=60)}     # XRD FWHM 33 deg
MG_GRIDS = (32, 40, 48, 64, 80)

STEPS = {
    "R0": dict(geom="sine", hollow=False, wall="iso", shell=None),
    "R1": dict(geom="random", hollow=False, wall="iso", shell=None),
    "R2": dict(geom="random", hollow=True, wall="iso", shell=None),
    "R3": dict(geom="random", hollow=True, wall="ti", shell=None),
    "R4": dict(geom="random", hollow=True, wall="ti", shell=SHELL_E[0]),
    "R4s": dict(geom="random", hollow=True, wall="ti", shell=SHELL_E[1]),
    "H0": dict(geom="handlin", hollow=False, wall="iso", shell=None, matrix=EPOXY),
    "H4": dict(geom="handlin", hollow=True, wall="ti", shell=SHELL_E[0], matrix=EPOXY),
    "R1w": dict(geom="random_single", hollow=False, wall="iso", shell=None),
    "H5": dict(geom="handlin_random", hollow=True, wall="ti", shell=SHELL_E[0], matrix=EPOXY, axial=2),
}


def jobs() -> list[dict]:
    """Priority order: frozen reproduction, then the build-up in order, then exports for morphoGen."""
    out = [dict(id="V0_n24", kind="frozen", n=24), dict(id="V0_n40", kind="frozen", n=40)]
    for step in ("R0", "R1", "R2", "R3", "R4"):
        out += [dict(id=f"{step}_n{n}", kind="solve", step=step, n=n) for n in GRIDS]
    out += [dict(id=f"H0_n{n}", kind="solve", step="H0", n=n) for n in GRIDS]
    out += [dict(id=f"H4_n{n}", kind="solve", step="H4", n=n) for n in GRIDS]
    out += [dict(id="R4s_n40", kind="solve", step="R4s", n=40)]
    out += [dict(id=f"{step}_n64", kind="solve", step=step, n=64) for step in ("R0", "R1", "R2")]
    out += [dict(id=f"R1w_n{n}", kind="solve", step="R1w", n=n) for n in GRIDS]
    out += [dict(id=f"H5_n{n}", kind="solve", step="H5", n=n) for n in GRIDS]
    for step in ("R0", "R1", "R2", "R3", "R4", "H0", "H4"):
        out += [dict(id=f"{step}_n{n}_export", kind="export", step=step, n=n) for n in MG_GRIDS if n not in GRIDS]
    return out


def sine_tortuosity(w: float = 0.2, wavelength: float = LAMBDA) -> float:
    ref = WavyFiber(base_center=np.zeros(2), wave_dir=np.array([1.0, 0.0]), phase=0.0,
                    amplitude=w * wavelength, wavelength=wavelength)
    return contour_length(ref, DOMAIN, 4000) / DOMAIN


def build_cell(step: str) -> tuple[TubeCell, dict]:
    """The step's cell; random cells are cached in cache/icmem2_lanec/cells (a cache only: rebuilt
    bit for bit from the seed if deleted)."""
    import pickle
    kind = STEPS[step]["geom"]
    if kind == "measured":
        c = MEASURED[STEPS[step]["cell"]]
        geom = generate_wavy_fiber_geometry(rng=np.random.default_rng(SEED), domain_size=DOMAIN, target_vf=c["vf"],
                                            waviness_ratio=c["w"], n_waves=c["n_waves"], n_samples=c["n_samples"])
        return cell_from_wavy(geom), dict(geometry=f"sinusoid w={c['w']} lambda/d={DOMAIN / c['n_waves']:g}",
                                          seed=SEED, target_vf=c["vf"], n_samples=c["n_samples"])
    cache = OUT / "cells" / f"{kind}.pkl"
    if kind.startswith(("random", "handlin_random")) and cache.exists():
        return pickle.loads(cache.read_bytes())
    built = _build_cell(kind)
    if kind.startswith(("random", "handlin_random")):
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(built))
        os.replace(tmp, cache)
    return built


def _build_cell(kind: str) -> tuple[TubeCell, dict]:
    if kind == "sine":
        geom = generate_wavy_fiber_geometry(rng=np.random.default_rng(SEED), domain_size=DOMAIN, target_vf=VF,
                                            waviness_ratio=0.2, n_waves=3, n_samples=40)
        return cell_from_wavy(geom), dict(geometry="sinusoid w=0.2 lambda/d=4, n_samples 40", seed=SEED)
    if kind == "random":
        tau = sine_tortuosity()
        cell = generate_random_tube_cell(np.random.default_rng(SEED), DOMAIN, DOMAIN, VF, tau,
                                         persistence=LAMBDA / (2 * np.pi), lambda_min=LAMBDA, n_samples=120)
        return cell, dict(geometry="periodic random slopes", seed=SEED, tortuosity_target=tau,
                          persistence=LAMBDA / (2 * np.pi), lambda_min=LAMBDA, n_samples=120)
    if kind == "random_single":
        tau = sine_tortuosity()
        cell = generate_random_tube_cell(np.random.default_rng(SEED), DOMAIN, DOMAIN, VF, tau,
                                         persistence=LAMBDA / (2 * np.pi), lambda_min=LAMBDA, n_samples=120,
                                         lambda_max=LAMBDA)
        return cell, dict(geometry="periodic random slopes, baseline wavelength only", seed=SEED,
                          tortuosity_target=tau, lambda_min=LAMBDA, lambda_max=LAMBDA, n_samples=120)
    if kind == "handlin_random":
        lam_h = 12.0
        tau = sine_tortuosity(0.1, lam_h)
        for vf in (0.18, 0.16, 0.14, 0.12, 0.10):
            try:
                cell = generate_random_tube_cell(np.random.default_rng(SEED), DOMAIN, 2 * DOMAIN, vf, tau,
                                                 persistence=lam_h / (2 * np.pi), lambda_min=lam_h, n_samples=240,
                                                 overlap="points", point_spacing=0.1, max_attempts_per_tube=20000)
                return cell, dict(geometry="periodic random slopes, 12 x 12 x 24 d, point overlap 0.1", seed=SEED,
                                  target_vf=vf, tortuosity_target=tau, persistence=lam_h / (2 * np.pi),
                                  lambda_min=lam_h, n_samples=240)
            except RuntimeError:
                continue
        raise RuntimeError("no H5 cell placeable down to Vf 0.10")
    # Handlin line-up: one wave per 12d (lambda/d = 12), w = 0.1, highest placeable Vf up to 0.18
    for vf in (0.18, 0.16, 0.14, 0.12, 0.10):
        try:
            geom = generate_wavy_fiber_geometry(rng=np.random.default_rng(SEED), domain_size=DOMAIN, target_vf=vf,
                                                waviness_ratio=0.1, n_waves=1, n_samples=60)
            return cell_from_wavy(geom), dict(geometry="sinusoid w=0.1 lambda/d=12", seed=SEED, target_vf=vf,
                                              n_samples=60)
        except RuntimeError:
            continue
    raise RuntimeError("no Handlin cell placeable down to Vf 0.10")


def quantise_tangent(t: np.ndarray, axis: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Round each tangent to whole degrees of (phi1, Phi) (morphoGen's Bunge convention, checked
    2 Dec: e_z of the crystal maps to (sin phi1 sin Phi, -cos phi1 sin Phi, cos Phi)). Returns the
    rounded tangents (3, *shape) and the integer angles (2, *shape)."""
    Phi = np.rint(np.degrees(np.arccos(np.clip(t[2], -1, 1))))
    phi1 = np.rint(np.degrees(np.arctan2(t[0], -t[1]))) % 360
    phi1 = np.where(Phi == 0, 0, phi1)
    p, P = np.radians(phi1), np.radians(Phi)
    tq = np.stack([np.sin(p) * np.sin(P), -np.cos(p) * np.sin(P), np.cos(P)])
    return tq, np.stack([phi1, Phi]).astype(np.int16)


def phases_for(step: str, n: int) -> tuple[VoxelPhases, TubeCell, dict, np.ndarray]:
    cell, meta = build_cell(step)
    cfg = STEPS[step]
    ph = voxelize_tubes(cell, n, n_axial=n * cfg.get("axial", 1), supersample=SS,
                        inner_radius=INNER if cfg["hollow"] else 0.0,
                        shell_thickness=SHELL_T if cfg["shell"] is not None else 0.0)
    tq, angles = quantise_tangent(ph.tangent)
    ph = VoxelPhases(ph.wall, ph.lumen, ph.shell, tq, ph.voxel_edge)
    return ph, cell, meta, angles


def materials(step: str) -> dict:
    cfg = STEPS[step]
    Em, num = cfg.get("matrix", PLA)
    out = {"matrix": isotropic_voigt(Em, num),
           "wall": isotropic_voigt(*TUBE_ISO) if cfg["wall"] == "iso"
           else transversely_isotropic_voigt(**{**WALL_TI, "g_lt": cfg.get("g_lt", WALL_TI["g_lt"])})}
    if cfg["shell"] is not None:
        out["shell"] = isotropic_voigt(cfg["shell"] * Em, num)
    return out


def node_level_set(cell: TubeCell, n: int) -> np.ndarray:
    """Distance to the nearest centreline minus the radius at nodes i*h (for morphoGen's XFEM)."""
    A, B = _segments(cell)
    tree = cKDTree(0.5 * (A + B))
    half = 0.5 * float(np.linalg.norm(B - A, axis=1).max())
    c = np.arange(n) * (cell.domain_size / n)
    nodes = np.stack(np.meshgrid(c, c, c, indexing="ij"), axis=-1).reshape(-1, 3)
    d = np.empty(len(nodes))
    for s in range(0, len(nodes), 200_000):
        dd, _ = _nearest_segment(nodes[s:s + 200_000], A, B, tree, half, 3.0)
        d[s:s + 200_000] = np.minimum(dd, 3.0)
    return (d - cell.radius).reshape(n, n, n).astype(np.float32)


def export(job: dict, ph: VoxelPhases, cell: TubeCell, angles: np.ndarray) -> Path:
    FIELDS.mkdir(parents=True, exist_ok=True)
    ns = SS**3
    path = FIELDS / f"{job['step']}_n{job['n']}.npz"
    two_phase = (not STEPS[job["step"]]["hollow"] and STEPS[job["step"]]["shell"] is None
                 and STEPS[job["step"]].get("axial", 1) == 1)
    mats = materials(job["step"])
    np.savez_compressed(
        path, wall=np.rint(ph.wall * ns).astype(np.uint8), lumen=np.rint(ph.lumen * ns).astype(np.uint8),
        shell=np.rint(ph.shell * ns).astype(np.uint8), angles=angles, ns=ns, domain=cell.domain_size,
        ls=node_level_set(cell, job["n"]) if two_phase else np.zeros((1, 1, 1), np.float32),
        C_matrix=mats["matrix"], C_wall=mats["wall"], C_shell=mats.get("shell", mats["matrix"]),
        C_lumen=mats["matrix"], two_phase=two_phase,
        tube_iso=np.array(TUBE_ISO), matrix_iso=np.array(STEPS[job["step"]].get("matrix", PLA)))
    return path


def solve_frozen(n: int) -> dict:
    """The frozen cell exactly as section 2 of the results record (supersample 2, no axial images), solved
    by the anisotropic path with the frozen reference: it must give the frozen E1."""
    geom = generate_wavy_fiber_geometry(rng=np.random.default_rng(SEED), domain_size=DOMAIN, target_vf=VF,
                                        waviness_ratio=0.2, n_waves=3, n_samples=40)
    lam, mu, vf = voxelize_wavy_fibers(geom, n, PLA, TUBE_ISO, supersample=2)
    lam0, mu0 = 0.5 * (lam.min() + lam.max()), 0.5 * (mu.min() + mu.max())
    C, infos = full_stiffness_tensor_fft_aniso(lame_fields_to_voigt_field(lam, mu), lam0=lam0, mu0=mu0,
                                               return_info=True, **SOLVE)
    C_ref = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, **SOLVE)
    e1, e2 = engineering_constants(C, axial=AXIS)
    e1r, _ = engineering_constants(C_ref, axial=AXIS)
    return dict(e1=e1, e2=e2, e1_rve_fft=e1r, C=C.tolist(), vf_voxel=vf, supersample=2, axial_images=False,
                iterations=max(i["iterations"] for i in infos), residual=max(i["error"] for i in infos))


def measured_job(job_id: str) -> dict | None:
    m = re.fullmatch(r"(M18|M10|Pl|Ph|P)_g([0-9.]+)_n(\d+)", job_id)
    if m is None:
        return None
    cell, g, n = m.group(1), float(m.group(2)), int(m.group(3))
    STEPS[f"{cell}_g{g:g}"] = dict(geom="measured", cell=cell, hollow=True, wall="ti", g_lt=g, shell=None,
                                   matrix=MEASURED[cell]["matrix"])
    return dict(id=job_id, kind="solve", step=f"{cell}_g{g:g}", n=n)


def run(job_id: str) -> None:
    job = measured_job(job_id) or next(j for j in jobs() if j["id"] == job_id)
    t0 = time.time()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    if job["kind"] == "frozen":
        row = {**job, **solve_frozen(job["n"])}
    else:
        ph, cell, meta, angles = phases_for(job["step"], job["n"])
        t_vox = time.time() - t0
        path = export(job, ph, cell, angles)
        row = {**job, **meta, "field": str(path.relative_to(ROOT)), "n_tubes": len(cell.polylines),
               "tortuosity_mean": float(np.mean([tortuosity(p) for p in cell.polylines])),
               "vf_wall": float(ph.wall.mean()), "vf_lumen": float(ph.lumen.mean()),
               "vf_shell": float(ph.shell.mean()), "vf_outer": float((ph.wall + ph.lumen).mean()),
               "seconds_voxel": round(t_vox, 1)}
        if job["kind"] == "solve":
            mats = materials(job["step"])
            field = stiffness_field(ph, mats["matrix"], mats["wall"], C_shell=mats.get("shell"))
            iso = STEPS[job["step"]]["wall"] == "iso"
            kw = {}
            if iso:   # frozen reference rule on the Lame fields of an isotropic field
                lam, mu = field[0, 1], field[3, 3]
                kw = dict(lam0=0.5 * (lam.min() + lam.max()), mu0=0.5 * (mu.min() + mu.max()))
            C, infos = full_stiffness_tensor_fft_aniso(field, return_info=True, **kw, **SOLVE)
            e1, e2 = engineering_constants(C, axial=AXIS)
            row.update(e1=e1, e2=e2, C=C.tolist(), reference=[infos[0]["lam0"], infos[0]["mu0"]],
                       iterations=max(i["iterations"] for i in infos), residual=max(i["error"] for i in infos),
                       converged=all(i["error"] < SOLVE["tol"] for i in infos))
    row.update(commit=commit, supersample=row.get("supersample", SS), axial_images=row.get("axial_images", True),
               grid=[job["n"], job["n"], job["n"] * STEPS.get(job.get("step"), {}).get("axial", 1)],
               cell_d=[DOMAIN, DOMAIN * STEPS.get(job.get("step"), {}).get("axial", 1)],
               solver="rve_fft_aniso", settings=SOLVE,
               seconds=round(time.time() - t0, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{job_id}.tmp"
    tmp.write_text(json.dumps(row, indent=1, default=float))
    os.replace(tmp, OUT / f"{job_id}.json")
    print(f"{job_id}: E1={row.get('e1', float('nan')):.4f} [{row['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        for j in jobs():
            print(j["id"])
