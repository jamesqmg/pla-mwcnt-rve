"""Gather the per-solve files of the ICMEM round into results/rve_icmem2_<family>.json and derive the
numbers (results/rve_icmem2_summary.json). Works on a partly finished queue: every block states how
many solves it rests on, and a block with missing solves says so. No solving.

The rules below were written before the results were read (2 Dec 2026):
- mesh limit (A2): h = 1/n. Fits over all grids at order 1 and order 2, and the same two over the
  three finest grids. The band is the spread of those four. The central value is the free-order
  (Richardson) fit when the series is monotone and that order lies in [0.5, 3]; it widens the band
  if it falls outside. Otherwise the central value is the middle of the band.
- dispersion (A4): paired differences against CoV = 0 on the same cell. Primary estimator: E1 moved
  to V_f = 0.07 by the rule of mixtures on the tube modulus (V_f differs between levels with arc
  length); raw E1 is reported too. 95% t interval, paired t test, Holm over the four levels.

    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_collect
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

from src.fe_rve.spike_icmem2_jobs import COVS, OUT_DIR, VF, build, fold_limit, jobs

ROOT = Path(__file__).parents[2]
RES = ROOT / "results"
E_M, E_F = 3.023, 1000.0


def retention(row: dict) -> float:
    return row["e1"] / (row["vf_voxel"] * E_F + (1 - row["vf_voxel"]) * E_M)


def folded_count(row: dict) -> int:
    """Recomputed here: solves finished before 3 Dec stored a count that dropped a factor of lambda."""
    if row["kind"] == "disp":
        return 0  # draws that would fold are redrawn
    if "choices" in row:
        return sum(f.amplitude / f.wavelength > fold_limit(f.wavelength, f.radius) for f in build(row)[0].fibers)
    return row["n_tubes"] if row["w"] > fold_limit(row["cell_d"][1] / row.get("n_waves", 1)) else 0


def at_nominal_vf(row: dict) -> float:
    return VF * (row["e1"] - (1 - row["vf_voxel"]) * E_M) / row["vf_voxel"] + (1 - VF) * E_M


def stat(x) -> dict:
    x = np.asarray(x, dtype=float)
    out = {"n": int(x.size), "mean": float(x.mean())}
    if x.size > 1:
        out["sd"] = float(x.std(ddof=1))
        half = float(stats.t.ppf(0.975, x.size - 1) * out["sd"] / np.sqrt(x.size))
        out["ci95"] = [out["mean"] - half, out["mean"] + half]
    return out


def mesh_limit(ns: list[int], es: list[float]) -> dict:
    order = np.argsort(ns)
    n, e = np.asarray(ns, float)[order], np.asarray(es, float)[order]
    h = 1.0 / n

    def fixed(p: int, last: slice) -> float:
        return float(np.polyfit(h[last] ** p, e[last], 1)[1])

    fits = {"order1_all": fixed(1, slice(None)), "order2_all": fixed(2, slice(None)),
            "order1_last3": fixed(1, slice(-3, None)), "order2_last3": fixed(2, slice(-3, None))}
    lo, hi = min(fits.values()), max(fits.values())
    steps = np.diff(e)
    monotone = bool(np.all(steps < 0) or np.all(steps > 0))
    central, p_free, free = (lo + hi) / 2, None, None
    if monotone and n.size >= 4:
        sol = least_squares(lambda q: q[0] + q[1] * (h / h[0]) ** q[2] - e, x0=[e[-1], e[0] - e[-1], 1.5])
        free, p_free = float(sol.x[0]), float(sol.x[2])
        if 0.5 <= p_free <= 3.0:
            central, lo, hi = free, min(lo, free), max(hi, free)
    return {"grids": [int(v) for v in n], "e1": e.tolist(), "monotone": monotone, "fits": fits,
            "free_limit": free, "free_order": p_free, "limit": central, "band": [lo, hi]}


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def straight_compliance_average(row0: dict, w: float) -> float:
    """Mean-field estimate for B2: the straight-tube composite rotated to the local slope of the
    sinusoid and averaged in series along the axis (off-axis lamina compliance)."""
    s = np.linalg.inv(np.array(row0["C"]))
    e1, e2 = 1 / s[2, 2], 0.5 / s[0, 0] + 0.5 / s[1, 1]
    nu = -0.5 * (s[0, 2] + s[1, 2]) / s[2, 2]
    g = 2.0 / (s[3, 3] + s[4, 4])
    z = np.linspace(0, 1, 20000, endpoint=False)
    t = np.arctan(2 * np.pi * w * np.cos(2 * np.pi * z))
    c, sn = np.cos(t), np.sin(t)
    return float(1.0 / np.mean(c**4 / e1 + sn**4 / e2 + (1 / g - 2 * nu / e1) * sn**2 * c**2))


def main() -> None:
    planned: dict[str, int] = {}
    for j in jobs():
        planned[j["family"]] = planned.get(j["family"], 0) + 1
    fam: dict[str, list[dict]] = {k: [] for k in planned}
    for j in jobs():
        path = OUT_DIR / f"{j['id']}.json"
        if path.exists():
            row = json.loads(path.read_text())
            fam[j["family"]].append(row | {"n_folded": folded_count(row)})
    summary: dict = {"progress": {k: [len(v), planned[k]] for k, v in fam.items()}}
    for name, rows in fam.items():
        if rows:
            (RES / f"rve_icmem2_{name}.json").write_text(json.dumps(
                {"meta": {"supersample": rows[0]["supersample"], "axial_images": True, "scheme": "willot",
                          "tol": 1e-4, "planned": planned[name], "solved": len(rows)}, "rows": rows}, indent=1))

    summary["not_converged"] = [r["id"] for v in fam.values() for r in v if not r["converged"]]
    summary["folded_fraction"] = {
        name: float(sum(r["n_folded"] for r in v) / sum(r["n_tubes"] for r in v)) for name, v in fam.items() if v}
    summary["fold_limit_w"] = {f"lambda_{x:g}": float(fold_limit(x)) for x in (2.67, 3, 4, 5.33, 6, 8, 12)}

    frozen = {r["seed"]: r["e1"] for r in json.loads((RES / "rve_fft_mc_ensemble.json").read_text())["realizations"]}
    for name in ("ens", "ens_s2"):
        if fam[name]:
            e = {r["seed"]: r["e1"] for r in fam[name]}
            summary[name] = {"e1": stat(list(e.values())), "median": float(np.median(list(e.values()))),
                             "e2": stat([r["e2"] for r in fam[name]]),
                             "vf": stat([r["vf_voxel"] for r in fam[name]]),
                             "retention": stat([retention(r) for r in fam[name]]),
                             "minus_frozen_paired": stat([v - frozen[s] for s, v in e.items()])}
    if fam["ens"] and fam["ens_s2"]:
        a, b = ({r["seed"]: r["e1"] for r in fam[k]} for k in ("ens", "ens_s2"))
        summary["supersample4_minus_2_paired"] = stat([a[s] - b[s] for s in a if s in b])
    if fam["wsweep"]:
        summary["wsweep"] = {str(r["w"]): {"e1": r["e1"], "e2": r["e2"], "vf": r["vf_voxel"],
                                           "retention": retention(r), "n_folded": r["n_folded"]} for r in fam["wsweep"]}

    series: dict[str, list[dict]] = {}
    if fam["mesh_base"]:
        series["base_s2026"] = fam["mesh_base"]
    for r in fam["mesh_pts"]:
        series.setdefault(r["point"], []).append(r)
    summary["mesh_limits"] = {}
    for name, rows in series.items():
        if len(rows) >= 3:
            vf = rows[-1]["vf_voxel"]
            out = mesh_limit([r["n"] for r in rows], [r["e1"] for r in rows])
            rom = vf * E_F + (1 - vf) * E_M
            out.update(vf=vf, n_folded=rows[0]["n_folded"], retention=out["limit"] / rom,
                       retention_band=[b / rom for b in out["band"]])
            summary["mesh_limits"][name] = out

    for name in ("lambda", "onewave"):
        summary[name] = [{k: r.get(k) for k in ("id", "w", "lod", "n_waves", "seed", "domain", "e1", "e2",
                                                  "vf_voxel", "n_tubes", "n_folded", "grid", "seconds")}
                         | {"retention": retention(r)} for r in fam[name]]
    summary["map"] = [{"vf_target": r["vf"], "w": r["w"], "vf": r["vf_voxel"], "e1": r["e1"], "e2": r["e2"],
                       "folded": r["n_folded"] > 0} for r in fam["map"]]

    # A5: E_t(w = 0.2) from four seeds (2026 from the map) and seven volume fractions
    cells = [r for r in fam["map"] if r["w"] == 0.2] + fam["vfseeds"]
    if len(cells) > 7:
        et = np.array([(r["e1"] - (1 - r["vf_voxel"]) * E_M) / r["vf_voxel"] for r in cells])
        by_seed = {s: float(np.mean([t for t, r in zip(et, cells) if r["seed"] == s])) for s in {r["seed"] for r in cells}}
        half = float(stats.t.ppf(0.975, et.size - 1) * et.std(ddof=1) * np.sqrt(1 + 1 / et.size))
        err = [abs(r["vf_voxel"] * et.mean() + (1 - r["vf_voxel"]) * E_M - r["e1"]) / r["e1"] for r in cells]
        summary["vf_rule"] = {"n_cells": int(et.size), "e_t": stat(et), "e_t_by_seed": by_seed,
                              "e_t_prediction95": [float(et.mean() - half), float(et.mean() + half)],
                              "e1_error_pct_mean": 100 * float(np.mean(err)), "e1_error_pct_max": 100 * float(np.max(err))}

    # A4
    disp = {(r["seed"], r["cov"]): r for r in fam["disp"]}
    levels = {}
    for cov in COVS[1:]:
        seeds = [s for s, c in disp if c == cov and (s, 0.0) in disp]
        if len(seeds) < 3:
            continue
        adj = [at_nominal_vf(disp[s, cov]) - at_nominal_vf(disp[s, 0.0]) for s in seeds]
        raw = [disp[s, cov]["e1"] - disp[s, 0.0]["e1"] for s in seeds]
        levels[str(cov)] = {"shift_vf_adjusted": stat(adj), "shift_raw": stat(raw),
                            "p": float(stats.ttest_1samp(adj, 0.0).pvalue),
                            "e1": stat([disp[s, cov]["e1"] for s in seeds])}
    for key, p in zip(levels, holm([v["p"] for v in levels.values()])):
        levels[key]["p_holm"] = p
    summary["dispersion"] = {"levels": levels,
                             "base_e1": stat([r["e1"] for r in fam["disp"] if r["cov"] == 0.0] or [np.nan])}
    fine = {(r["seed"], r["cov"]): r for r in fam["disp56"]}
    seeds = [s for s, c in fine if c == 0.6 and all(k in d for d in (fine, disp) for k in ((s, 0.0), (s, 0.6)))]
    if len(seeds) >= 3:
        gap = [(at_nominal_vf(fine[s, 0.6]) - at_nominal_vf(fine[s, 0.0]))
               - (at_nominal_vf(disp[s, 0.6]) - at_nominal_vf(disp[s, 0.0])) for s in seeds]
        summary["dispersion"]["grid56_minus_40_on_shift_cov0.6"] = stat(gap)
    old = {}
    for r in fam["disp_old"]:
        old.setdefault(str(r["cov"]), []).append(r["e1"])
    summary["dispersion_old_design"] = {k: stat(v) for k, v in old.items()}

    # B2, B3
    if fam["single"]:
        summary["single_tube"] = [{"n_ax": r["n_ax"], "grid": r["grid"], "e1": r["e1"], "vf": r["vf_voxel"],
                                   "retention": retention(r)} for r in fam["single"]]
    straight = [r for r in fam["wsweep"] if r["w"] == 0.0]
    if straight:
        r0 = straight[0]
        summary["mean_field"] = {
            str(w): {"e1": straight_compliance_average(r0, w),
                     "retention": straight_compliance_average(r0, w) / (r0["vf_voxel"] * E_F + (1 - r0["vf_voxel"]) * E_M)}
            for w in (0.1, 0.2, 0.3)}
    summary["mixing"] = {r["id"].split("__")[1]: {"e1": r["e1"], "e2": r["e2"]} for r in fam["mixing"]}

    (RES / "rve_icmem2_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["progress"]))


if __name__ == "__main__":
    main()
