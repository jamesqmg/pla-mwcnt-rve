"""Paper-strengthening physics on the converged FFT wavy-E1 result (sec 17).

Now that wavy-absolute-E1 CONVERGES (~13.5 GPa, sec 17), two results that were
previously un-reportable become available:
  (A) Waviness knockdown curve E1(w), E2(w) for w = 0, 0.1, 0.2, 0.3 -- the
      absolute-modulus-vs-tortuosity trend (sec 11 flagged this as blocked while
      absolute E1 didn't converge). w=0 is cross-checked vs Halpin-Tsai / MT.
  (B) Monte Carlo ensemble over microstructure realizations at w=0.2 -> mean +-
      std of E1/E2. This ties the FE-RVE directly to the thesis's core UQ theme:
      the spread comes from not knowing where fibers sit, the same
      characterize-the-spread instinct as the Bootstrap/Bayesian work.

Uses n=40 as the production resolution (justified: the sec-17 plateau showed
n=40 == n=48 to 2 dp). Run:
  PYTHONPATH=. python -m src.fe_rve.spike_fft_wavy_ensemble
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.uq.micromechanics import halpin_tsai_modulus
from src.uq.mori_tanaka import mori_tanaka_modulus_aligned
from src.uq.rve_fft import full_stiffness_tensor_fft, voxelize_wavy_fibers
from src.uq.rve_stiffness import engineering_constants
from src.uq.rve_wavy_geometry import generate_wavy_fiber_geometry

DOMAIN, VF, N_WAVES, N_SAMPLES, AXIS = 12.0, 0.07, 3, 40, 2
MATRIX, FIBER = (3.023, 0.35), (1000.0, 0.2)
N_SIDE, TOL, SCHEME = 40, 1e-4, "willot"
W_SWEEP = [0.0, 0.1, 0.2, 0.3]
MC_SEEDS = [2026, 2027, 2028, 2029, 2030, 2031]  # w=0.2 realizations
ROOT = Path(__file__).parents[2]
OUT = ROOT / "results" / "rve_fft_ensemble.json"


def _solve(geom):
    lam, mu, vf = voxelize_wavy_fibers(geom, N_SIDE, MATRIX, FIBER)
    C = full_stiffness_tensor_fft(lam, mu, domain_size=DOMAIN, tol=TOL,
                                  max_iter=8000, scheme=SCHEME)
    e1, e2 = engineering_constants(C, axial=AXIS)
    return float(e1), float(e2), float(vf)


def main() -> None:
    out: dict = {"meta": {"n_side": N_SIDE, "tol": TOL, "scheme": SCHEME,
                          "domain": DOMAIN, "target_vf": VF}}

    def save():
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=2))

    # (A) waviness knockdown sweep, fixed seed 2026 --------------------------
    print("=== (A) waviness knockdown sweep (n=40, seed 2026) ===", flush=True)
    out["waviness_sweep"] = {}
    e1_0 = None
    for w in W_SWEEP:
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(2026),
            waviness_ratio=w, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
        )
        t = time.time()
        e1, e2, vf = _solve(geom)
        if w == 0.0:
            e1_0 = e1
        knock = e1 / e1_0 if e1_0 else float("nan")
        print(f"  w={w:.2f}: E1={e1:.3f} E2={e2:.3f} GPa  vf={vf:.3f}  "
              f"E1/E1(0)={knock:.3f}  [{time.time()-t:.0f}s]", flush=True)
        out["waviness_sweep"][f"{w:.2f}"] = {
            "e1": e1, "e2": e2, "vf": vf, "knockdown": knock, "n_fibers": len(geom.fibers)}
        save()

    # w=0 analytical cross-check (continuous fibers -> large aspect ratio) ---
    vf0 = out["waviness_sweep"]["0.00"]["vf"]
    ar = 1e4  # continuous through-fiber -> effectively infinite aspect ratio
    ht = float(halpin_tsai_modulus(FIBER[0], MATRIX[0], vf0, ar))
    mt = float(mori_tanaka_modulus_aligned(FIBER[0], FIBER[1], MATRIX[0], MATRIX[1], vf0, ar))
    rom = vf0 * FIBER[0] + (1 - vf0) * MATRIX[0]
    print(f"\n  w=0 analytical cross-check @ vf={vf0:.3f}: "
          f"FFT E1={e1_0:.2f}  ROM={rom:.2f}  Halpin-Tsai={ht:.2f}  MT-aligned={mt:.2f}",
          flush=True)
    out["w0_analytical_check"] = {"fft_e1": e1_0, "rom": rom, "halpin_tsai": ht,
                                  "mori_tanaka_aligned": mt, "vf": vf0}
    save()

    # (B) Monte Carlo ensemble at w=0.2 -------------------------------------
    print("\n=== (B) Monte Carlo ensemble (w=0.2, n=40) ===", flush=True)
    out["mc_ensemble"] = {"w": 0.2, "realizations": []}
    e1s, e2s = [], []
    for seed in MC_SEEDS:
        geom = generate_wavy_fiber_geometry(
            target_vf=VF, domain_size=DOMAIN, rng=np.random.default_rng(seed),
            waviness_ratio=0.2, n_waves=N_WAVES, n_samples=N_SAMPLES, axis=AXIS,
        )
        t = time.time()
        e1, e2, vf = _solve(geom)
        e1s.append(e1)
        e2s.append(e2)
        print(f"  seed={seed}: E1={e1:.3f} E2={e2:.3f} GPa  vf={vf:.3f}  "
              f"nfib={len(geom.fibers)}  [{time.time()-t:.0f}s]", flush=True)
        out["mc_ensemble"]["realizations"].append(
            {"seed": seed, "e1": e1, "e2": e2, "vf": vf})
        out["mc_ensemble"]["e1_mean"] = float(np.mean(e1s))
        out["mc_ensemble"]["e1_std"] = float(np.std(e1s, ddof=1)) if len(e1s) > 1 else 0.0
        out["mc_ensemble"]["e2_mean"] = float(np.mean(e2s))
        out["mc_ensemble"]["e2_std"] = float(np.std(e2s, ddof=1)) if len(e2s) > 1 else 0.0
        save()

    m = out["mc_ensemble"]
    print(f"\n  ensemble (n={len(e1s)}): E1 = {m['e1_mean']:.2f} +- {m['e1_std']:.2f} GPa, "
          f"E2 = {m['e2_mean']:.2f} +- {m['e2_std']:.2f} GPa", flush=True)
    print(f"\nWrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
