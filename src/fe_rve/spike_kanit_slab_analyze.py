"""Analysis of the slab RVE-size study, exactly as pre-registered in
docs/slab-analysis-plan.md ("Slab study: analysis fixed before the runs").

    PYTHONPATH=. python -m src.fe_rve.spike_kanit_slab_analyze

Reads results/rve_kanit_slab.json (and rve_kanit_tail.json when it exists), writes
results/rve_kanit_slab_analysis.json and prints a summary. numpy and scipy only.
Anything not in the pre-registration is labelled POST HOC in the output.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
RES = ROOT / "results"
SLAB, TAIL, FROZEN = RES / "rve_kanit_slab.json", RES / "rve_kanit_tail.json", RES / "rve_fft_mc_ensemble.json"
OUT = RES / "rve_kanit_slab_analysis.json"
SLOPE, SLOPE_REL = 147.0, 0.20           # dE1/dVf (GPa), pre-registered, +-20%
VF = 0.07
MARGIN = 0.5                             # GPa, a third of the +-1.5 GPa discretisation band
N_BOOT = 20000
FRESH_BRIDGE = range(2026, 2050)
STIFF = {12: (2030, 2040), 8: (3007,)}   # tail seeds named stiff; the rest are bulk
RHO_HI, RHO_LO = 0.85, 0.75
RNG = np.random.default_rng(0)


def _rows(data: dict, key: str) -> list[dict]:
    return [r for r in data["cells"].get(key, []) if "failed" not in r]


def _boot_mean(x: np.ndarray, n: int = N_BOOT) -> np.ndarray:
    return x[RNG.integers(0, len(x), (n, len(x)))].mean(axis=1)


def _ci(b: np.ndarray, level: float) -> list[float]:
    a = (1 - level) / 2
    return [float(np.quantile(b, a)), float(np.quantile(b, 1 - a))]


def per_width(data: dict) -> dict:
    out = {}
    for key in sorted(data["cells"], key=lambda k: int(k[1:])):
        rows = _rows(data, key)
        e, v = np.array([r["e1"] for r in rows]), np.array([r["vf"] for r in rows])
        out[key] = {"n_xy": rows[0]["n_xy"], "N_fibres": rows[0]["n_fibres"], "width_d": rows[0]["width_d"],
                    "n_cells": len(rows), "n_failed": len(data["cells"][key]) - len(rows),
                    "all_converged": all(r["converged"] for r in rows),
                    "vf_mean": float(v.mean()), "e1_mean": float(e.mean()), "e1_sd": float(e.std(ddof=1)),
                    "e1_se": float(e.std(ddof=1) / np.sqrt(len(e))),
                    "sd_sqrtN": float(e.std(ddof=1) * np.sqrt(rows[0]["n_fibres"])),
                    "e1": e.tolist(), "vf": v.tolist()}
    return out


def adjusted_w39(w: dict) -> np.ndarray:
    """Per-seed E1 at Vf = 0.07 for width 39 (pre-registered: dE1/dVf = 147 GPa)."""
    return np.array(w["e1"]) + SLOPE * (VF - np.array(w["vf"]))


def mu_inf(w: dict) -> dict:
    a, b = w["w78"], w["w103"]
    diff = a["e1_mean"] - b["e1_mean"]
    se = np.hypot(a["e1_se"], b["e1_se"])
    if abs(diff) < 2 * se:
        e = np.array(a["e1"] + b["e1"])
        return {"rule": "pooled mean of widths 78 and 103 (differ by < 2 SE)", "diff_78_minus_103": diff,
                "se_diff": float(se), "z": float(diff / se), "mu_inf": float(e.mean())}
    return {"rule": "78 and 103 differ by >= 2 SE: weighted fit mu(N) = mu_inf + b/N required", "diff_78_minus_103": diff,
            "se_diff": float(se), "z": float(diff / se), "mu_inf": None}


def delta_test(w: dict, ref: dict) -> dict:
    """Delta = mu(39, adjusted) - mu_inf, with bootstrap intervals; slope uncertainty propagated."""
    e39, v39 = np.array(w["w39"]["e1"]), np.array(w["w39"]["vf"])
    pool = np.array(w["w78"]["e1"] + w["w103"]["e1"])
    dvf = float(VF - v39.mean())
    deltas = np.empty(N_BOOT)
    for i in range(N_BOOT):
        s = SLOPE * (1 + RNG.uniform(-SLOPE_REL, SLOPE_REL))      # slope uncertainty, uniform +-20%
        a = e39[RNG.integers(0, len(e39), len(e39))].mean() + s * dvf
        b = pool[RNG.integers(0, len(pool), len(pool))].mean()
        deltas[i] = a - b
    delta = float(e39.mean() + SLOPE * dvf - pool.mean())
    ci90, ci95 = _ci(deltas, 0.90), _ci(deltas, 0.95)
    if ci90[0] > -MARGIN and ci90[1] < MARGIN:
        verdict = "ADEQUATE: 90% interval inside +-0.5 GPa"
    elif (ci95[0] > 0 or ci95[1] < 0) and abs(delta) > MARGIN:
        verdict = "NOT ADEQUATE: 95% interval excludes 0 and |delta| > 0.5 GPa"
    else:
        verdict = "INCONCLUSIVE"
    overturn = ci95[1] < -MARGIN or ci95[0] > MARGIN
    return {"delta_GPa": delta, "se_delta": float(deltas.std()), "ci90": ci90, "ci95": ci95, "verdict": verdict,
            "overturns_12d_adequate": bool(overturn), "mu39_adjusted": float(e39.mean() + SLOPE * dvf),
            "dvf_39": dvf, "power_note": "adequacy can be shown only if |delta| is below about 1.645*SE - 0.5 margin"}


def scatter(w: dict) -> dict:
    keys = sorted(w, key=lambda k: int(k[1:]))
    N = np.array([w[k]["N_fibres"] for k in keys], float)
    sd = np.array([w[k]["e1_sd"] for k in keys])
    n = np.array([w[k]["n_cells"] for k in keys])
    slope = float(np.polyfit(np.log(N), np.log(sd), 1)[0])
    boots = np.empty(N_BOOT)
    arr = {k: np.array(w[k]["e1"]) for k in keys}
    for i in range(N_BOOT):
        s = np.array([arr[k][RNG.integers(0, len(arr[k]), len(arr[k]))].std(ddof=1) for k in keys])
        boots[i] = np.polyfit(np.log(N), np.log(s), 1)[0]
    ci95 = _ci(boots, 0.95)
    cells12 = float((1.96 * w["w39"]["e1_sd"] / (0.02 * w["w39"]["e1_mean"])) ** 2)
    return {"slope_log_sd_vs_logN": slope, "ci95": ci95,
            "consistent_with_minus_half": bool(ci95[0] <= -0.5 <= ci95[1]),
            "sd_sqrtN": {k: w[k]["sd_sqrtN"] for k in keys},
            "cells_of_12d_for_2pct_at_95pct_on_the_mean": cells12,
            "single_12d_cell_rel_halfwidth_95pct": float(1.96 * w["w39"]["e1_sd"] / w["w39"]["e1_mean"]),
            "n_cells": n.tolist()}


def bridge(slab: dict) -> dict:
    """E1(width-39 slab) - E1(frozen cube), paired over seeds 2026..2049 (seam plus voxel-edge offset)."""
    frozen = {r["seed"]: r["e1"] for r in json.loads(FROZEN.read_text())["realizations"]}
    pairs = [(r["seed"], r["e1"], frozen[r["seed"]]) for r in _rows(slab, "w39") if r["seed"] in frozen and r["seed"] in FRESH_BRIDGE]
    d = np.array([s - f for _, s, f in pairs])
    b = _boot_mean(d)
    return {"n_pairs": len(d), "mean_diff_GPa": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
            "ci95": _ci(b, 0.95), "frozen_cube_mean_GPa": float(np.mean([f for *_, f in pairs])),
            "slab39_mean_GPa": float(np.mean([s for _, s, _ in pairs])),
            "rel_diff_pct": float(100 * d.mean() / np.mean([f for *_, f in pairs])),
            "note": "seam tiling plus voxel-edge offset (slab edge 4/13 d = 0.3077, frozen cube n = 40 edge 0.3); not Vf-adjusted"}


def tail() -> dict:
    """rho = [E_s(fine)/mean_bulk(fine) - 1] / [E_s(coarse)/mean_bulk(coarse) - 1]."""
    if not TAIL.exists():
        return {"status": "rve_kanit_tail.json not present yet"}
    tail_rows = json.loads(TAIL.read_text())["cells"]
    frozen = {r["seed"]: r["e1"] for r in json.loads(FROZEN.read_text())["realizations"]}
    size = json.loads((RES / "rve_kanit_size.json").read_text())["cells"]
    coarse = {12: frozen, 8: {r["seed"]: r["e1"] for r in size["8d"]}}
    out = {}
    for edge, stiff in STIFF.items():
        key = next((k for k in tail_rows if k.startswith(f"{edge}d_")), None)
        if key is None:
            out[f"{edge}d"] = {"status": "no tail rows yet"}
            continue
        fine = {r["seed"]: r for r in tail_rows[key]}
        bulk = [s for s in fine if s not in stiff]
        if not bulk or not all(s in fine for s in stiff):
            out[f"{edge}d"] = {"status": "incomplete", "have": sorted(fine)}
            continue
        eb_f = np.mean([fine[s]["e1"] for s in bulk])
        eb_c = np.mean([coarse[edge][s] for s in bulk])
        per = {}
        for s in stiff:
            ex_f, ex_c = fine[s]["e1"] / eb_f - 1, coarse[edge][s] / eb_c - 1
            rho = ex_f / ex_c
            per[str(s)] = {"excess_fine": float(ex_f), "excess_coarse": float(ex_c), "rho": float(rho),
                           "min_gap_d": fine[s]["min_gap_d"],
                           "reading": "excess persists (consistent with a real arrangement)" if rho >= RHO_HI
                           else "artefact dominated" if rho <= RHO_LO else "inconclusive"}
        out[f"{edge}d"] = {"mesh_fine": fine[stiff[0]]["n_side"], "bulk_seeds": bulk,
                           "bulk_min_gap_d": {str(s): fine[s]["min_gap_d"] for s in bulk}, "stiff": per}
    return out


def main() -> None:
    slab = json.loads(SLAB.read_text())
    w = per_width(slab)
    ref = mu_inf(w)
    res = {"per_width": {k: {kk: vv for kk, vv in v.items() if kk not in ("e1", "vf")} for k, v in w.items()},
           "mu_inf": ref,
           "delta": delta_test(w, ref) if ref["mu_inf"] is not None else {"status": "needs the 1/N fit; not run (pre-registered branch)"},
           "scatter": scatter(w), "bridge_paired_2026_2049": bridge(slab), "tail": tail(),
           "preregistration": "docs/slab-analysis-plan.md, section 'Slab study: analysis fixed before the runs'",
           "complete": all(v["n_cells"] == c for v, c in zip(w.values(), (30, 20, 16, 12)))}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
