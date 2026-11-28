"""Extended rigor on the converged FFT homogenizer (sec 17), tier 2.

  (A) RVE-size / representativeness study: hold Vf=0.07, w=0.2 and voxel spacing
      h fixed while growing the domain (=> more fibers). A representative volume
      element must give a domain-size-independent E1. Confirms the n=40/domain=12
      cell is large enough, not an artifact of too few fibers.
  (B) FFT straight-fiber Vf sweep vs analytical (Halpin-Tsai / Mori-Tanaka): the
      spectral solver's E1/E2 across volume fraction, cross-checked against the
      closed-form bounds the paper already carries (Fig 3 basis). w=0 (straight,
      converged) so the analytical comparison is clean.

Run:  PYTHONPATH=. python -m src.fe_rve.spike_fft_rigor
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.uq.micromechanics import halpin_tsai_modulus
from src.uq.mori_tanaka import mori_tanaka_modulus_aligned
from src.uq.rve_fft import (
    full_stiffness_tensor_fft,
    voxelize_straight_fibers,
    voxelize_wavy_fibers,
)
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry

VF, N_WAVES, N_SAMPLES, AXIS = 0.07, 3, 40, 2
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
TOL, SCHEME = 1e-4, "willot"
H_REF = 12.0 / 40.0  # fixed voxel spacing => n = round(domain / H_REF)
ROOT = Path(__file__).parents[2]
OUT = ROOT / "results" / "rve_fft_rigor.json"


def _e1e2(lam, mu, domain):
    C = full_stiffness_tensor_fft(lam, mu, domain_size=domain, tol=TOL,
                                  max_iter=8000, scheme=SCHEME)
    return engineering_constants(C, axial=AXIS)


def main() -> None:
    out: dict = {"meta": {"tol": TOL, "scheme": SCHEME, "target_vf": VF, "h_ref": H_REF}}

    def save():
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=2))

    # (A) RVE-size study: domain 8/12/16 at fixed voxel spacing, w=0.2 ---------
    print("=== (A) RVE-size study (w=0.2, fixed h, seed 2026) ===", flush=True)
    out["rve_size"] = {}
    for domain in (8.0, 12.0, 16.0):
        n = int(round(domain / H_REF))
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=domain, rng=np.random.default_rng(2026),
            waviness_ratio=0.2, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
        )
        lam, mu, vf = voxelize_wavy_fibers(geom, n, MATRIX, FIBER)
        t = time.time()
        e1, e2 = _e1e2(lam, mu, domain)
        print(f"  domain={domain:.0f} n={n} nfib={len(geom.fibers)} vf={vf:.3f}: "
              f"E1={e1:.3f} E2={e2:.3f}  [{time.time()-t:.0f}s]", flush=True)
        out["rve_size"][f"domain_{domain:.0f}"] = {
            "n": n, "n_fibers": len(geom.fibers), "vf": vf, "e1": float(e1), "e2": float(e2)}
        save()

    # (B) straight-fiber Vf sweep vs analytical -------------------------------
    print("\n=== (B) straight-fiber Vf sweep vs analytical (n=40) ===", flush=True)
    out["vf_sweep"] = {}
    domain, n, ar = 12.0, 40, 1e4
    for vf_target in (0.03, 0.05, 0.07, 0.10, 0.15):
        # choose fibers-per-side to approach target Vf: Vf ~ n_f * pi r^2 / domain^2
        # (radius 0.5); solve for grid count, round to nearest square.
        per_area = np.pi * 0.5**2 / domain**2
        n_side = max(1, int(round(np.sqrt(vf_target / per_area))))
        lam, mu, vf = voxelize_straight_fibers(
            n=n, domain_size=domain, radius=0.5, axis=AXIS,
            matrix=MATRIX, fiber=FIBER, n_fibers_per_side=n_side)
        t = time.time()
        e1, e2 = _e1e2(lam, mu, domain)
        ht = float(halpin_tsai_modulus(FIBER[0], MATRIX[0], vf, ar))
        mt = float(mori_tanaka_modulus_aligned(FIBER[0], FIBER[1], MATRIX[0], MATRIX[1], vf, ar))
        rom = vf * FIBER[0] + (1 - vf) * MATRIX[0]
        print(f"  Vf~{vf:.3f} (grid {n_side}x{n_side}): FFT E1={e1:.2f} E2={e2:.2f} | "
              f"ROM={rom:.2f} HT={ht:.2f} MT={mt:.2f}  [{time.time()-t:.0f}s]", flush=True)
        out["vf_sweep"][f"{vf:.3f}"] = {
            "vf": float(vf), "fft_e1": float(e1), "fft_e2": float(e2),
            "rom": rom, "halpin_tsai": ht, "mori_tanaka_aligned": mt}
        save()

    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
