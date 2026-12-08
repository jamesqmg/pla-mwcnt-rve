"""ICMEM round 2: collect the per-job files into results/rve_icmem2_lanec.json.

Mesh limit (stated rule, written before the numbers): on the last three grids of a step, fit
E = E_inf + a h and E = E_inf + b h^2 by least squares; the band is [min, max] of the two limits and the
quoted value its midpoint. Where the three values move monotonically, the free-order Richardson limit
is reported beside it (order p solved from the three points). h = 12 / n in tube diameters.

R5 (orientation spread) is a two-scale average of the R4 tensor (no solve): tube-cell orientations
about the road axis with polar angle density proportional to exp(-theta^2 / 2 s^2) sin(theta), azimuth
uniform; Voigt (average C) and Reuss (average S) bound the in-road modulus. The spread s comes from
the XRD azimuthal FWHM of Patanwala et al. 2018 (22 to 33 degrees at Qr near 1, Fig. 6c to e), as a
Gaussian (s = FWHM / 2.355), after removing in quadrature the projected tangent spread the cell
already has; when the cell's own spread exceeds the measured one, nothing is added and that is
reported (the measurement then bounds the tube waviness, not the misalignment).

Line-ups: C2(a) Handlin et al. 2013 measured about 6.4 GPa along the tubes at 18% (neat epoxy 3.1);
C2(b) Patanwala et al. 2018 measured dE/dVf = 51.6 GPa (initial slope) for printed CNT/PLA, roads along
the load. Both are compared through the effective tube modulus E_t = (E1 - (1 - Vf) E_m) / Vf.

    PYTHONPATH=. python -m src.fe_rve.spike_icmem2_lanec_collect
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from src.fe_rve.spike_icmem2_lanec import DOMAIN, PLA, EPOXY, build_cell
from src.uq.rve_fft_aniso import rotate_voigt, rotation_e3_to

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "cache" / "icmem2_lanec"
OUT = ROOT / "results" / "rve_icmem2_lanec.json"
HANDLIN = dict(vf=0.18, e1_measured=6.4, e_matrix=3.1, source="Handlin et al. 2013, J. Appl. Phys. 114:224310")
PATANWALA = dict(dE_dVf=51.6, fwhm_deg=(22.0, 33.0), source="Patanwala et al. 2018, Polym. Compos. 39:E1060")


RHO_CNT, RHO_PLA = 1.8, 1.24      # g/cm3: Patanwala et al.'s CNT assumption; PLA by ASTM D792 (Da Silva et al. 2025)
# Measured printed (and one moulded) PLA/MWCNT moduli. rel = E / E(0 wt%) from the same paper.
MEASURED = [
    dict(paper="vidakis2021", strict_set=True, process="FFF, raster 45 deg to load, Type V; moduli from crosshead "
         "(neat 0.284 GPa), so only ratios are used", points=[(0.5, 298.4 / 284.3), (1.0, 380.1 / 284.3),
                                                              (2.5, 360.3 / 284.3), (5.0, 358.7 / 284.3)]),
    dict(paper="luo2018", strict_set=False, process="3D printed; moduli 78 to 134 MPa (crosshead), ratios only",
         points=[(1.0, 108.5 / 78.4), (3.0, 127.6 / 78.4), (5.0, 134.4 / 78.4), (7.0, 114.8 / 78.4)]),
    dict(paper="dasilva2025", strict_set=False, process="injection moulded (not printed), PLA 3.023 GPa (our matrix)",
         points=[(0.99, 3.039 / 3.023), (1.96, 3.156 / 3.023), (2.91, 3.120 / 3.023), (3.85, 3.234 / 3.023)]),
]


def vf_from_wt(wt_pct: float) -> float:
    w = wt_pct / 100.0
    return (w / RHO_CNT) / (w / RHO_CNT + (1 - w) / RHO_PLA)


def measured_lineup(em: float = PLA[0]) -> list[dict]:
    """Effective tube modulus each measurement implies if every tube lay along the load (an upper
    reading for anything less aligned): E_t = E_m + (rel - 1) E_m / Vf."""
    rows = []
    for m in MEASURED:
        for wt, rel in m["points"]:
            vf = vf_from_wt(wt)
            rows.append(dict(paper=m["paper"], strict_set=m["strict_set"], wt_pct=wt, vf=vf, rel=rel,
                             e_t_implied=em + (rel - 1) * em / vf))
    rows.append(dict(paper="patanwala2018", strict_set=False, process="FDM, roads along the load, slope at low Vf",
                     e_t_implied=em + PATANWALA["dE_dVf"]))
    return rows


def w_for_spread(s_deg: float, lam_over_d: float = 4.0) -> float:
    """Waviness w of planar sinusoids (random wave direction) whose tangent angle, projected on a plane
    containing the axis, has rms s_deg."""
    ph = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    ps = np.linspace(0, np.pi, 200, endpoint=False)
    P, S = np.meshgrid(ph, ps)

    def rms(w: float) -> float:
        return float(np.degrees(np.sqrt(np.mean(np.arctan(2 * np.pi * w * np.cos(P) * np.cos(S)) ** 2))))

    return float(brentq(lambda w: rms(w) - s_deg, 1e-6, 1.0))


def mesh_limit(ns: list[int], es: list[float]) -> dict:
    if len(ns) < 3:
        return {"grids": ns, "values": es, "limit": None}
    ns, es = ns[-3:], es[-3:]
    h = DOMAIN / np.asarray(ns, float)
    e = np.asarray(es, float)
    lims = []
    for p in (1, 2):
        A = np.column_stack([np.ones(3), h**p])
        lims.append(float(np.linalg.lstsq(A, e, rcond=None)[0][0]))
    out = {"grids": ns, "values": es, "first_order": lims[0], "second_order": lims[1],
           "band": [min(lims), max(lims)], "limit": 0.5 * (lims[0] + lims[1])}
    d1, d2 = e[0] - e[1], e[1] - e[2]
    if d1 * d2 > 0:
        def f(p: float) -> float:   # (e0 - e1) / (e1 - e2) = (h0^p - h1^p) / (h1^p - h2^p)
            return (h[0] ** p - h[1] ** p) / (h[1] ** p - h[2] ** p) - d1 / d2
        try:
            p = brentq(f, 0.05, 8.0)
            out["richardson"] = {"p": p, "limit": float(e[2] - d2 * h[2] ** p / (h[1] ** p - h[2] ** p))}
        except ValueError:
            out["richardson"] = None
    return out


def projected_tangent_spread(step: str) -> dict:
    """Length-weighted angle of the tube tangents projected on a plane containing the road axis (z),
    as XRD with the beam normal to the layer sees it: rms, and FWHM of a histogram."""
    cell, _ = build_cell(step)
    ang, wts = [], []
    for poly in cell.polylines:
        seg = np.diff(poly, axis=0)
        L = np.linalg.norm(seg, axis=1)
        for k in (0, 1):     # both transverse directions as the in-plane one
            ang.append(np.degrees(np.arctan2(seg[:, k], seg[:, 2])))
            wts.append(L)
    ang, wts = np.concatenate(ang), np.concatenate(wts)
    hist, edges = np.histogram(ang, bins=np.arange(-90, 91, 2), weights=wts)
    half = hist.max() / 2
    above = np.nonzero(hist >= half)[0]
    return {"rms_deg": float(np.sqrt(np.average(ang**2, weights=wts))),
            "fwhm_deg": float(edges[above[-1] + 1] - edges[above[0]]),
            "sd_gauss_equiv_deg": float(np.sqrt(np.average(ang**2, weights=wts)))}


def orientation_average(C: np.ndarray, s_deg: float) -> dict:
    if s_deg <= 0:
        e = 1.0 / np.linalg.inv(C)[2, 2]
        return {"voigt": e, "reuss": e}
    s = np.radians(s_deg)
    th = np.linspace(0, min(np.pi / 2, 5 * s), 121)
    ps = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    w_th = np.exp(-th**2 / (2 * s**2)) * np.sin(th)
    Cs, Ss, W = np.zeros((6, 6)), np.zeros((6, 6)), 0.0
    for t, wt in zip(th, w_th):
        if wt == 0:
            continue
        for p in ps:
            axis = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
            R = rotation_e3_to(axis)
            Cr = rotate_voigt(C, R)
            Cs += wt * Cr
            Ss += wt * np.linalg.inv(Cr)
            W += wt
    return {"voigt": float(1.0 / np.linalg.inv(Cs / W)[2, 2]), "reuss": float(1.0 / (Ss / W)[2, 2])}


def eff_tube(e1: float, vf: float, em: float) -> float:
    return (e1 - (1 - vf) * em) / vf


def main() -> None:
    ours = {p.stem: json.loads(p.read_text()) for p in SRC.glob("*.json")}
    mg = {p.stem: json.loads(p.read_text()) for p in (SRC / "mg").glob("*.json")}
    report = {"note": "ICMEM round 2. Not frozen until copied to docs/results-icmem2.md.",
              "frozen_reproduction": {k: {x: ours[k][x] for x in ("e1", "e1_rve_fft", "residual", "seconds")}
                                      for k in ("V0_n24", "V0_n40") if k in ours},
              "steps": {}}
    for step in ("R0", "R1", "R1w", "R2", "R3", "R4", "R4s", "H0", "H4", "H5"):
        rows = sorted((v for v in ours.values() if v.get("step") == step and "e1" in v), key=lambda r: r["n"])
        if not rows:
            continue
        entry = {"ours": mesh_limit([r["n"] for r in rows], [r["e1"] for r in rows]),
                 "ours_rows": [{k: r.get(k) for k in ("n", "e1", "e2", "vf_outer", "vf_wall", "n_tubes", "iterations",
                                                      "residual", "converged", "seconds")} for r in rows]}
        for meth in ("fft", "xfem"):
            m = sorted(((int(k.split("_n")[1].split("_")[0]), v["e1"]) for k, v in mg.items()
                        if k.startswith(f"{step}_n") and k.endswith(meth)))
            if m:
                entry[f"morphogen_{meth}"] = mesh_limit([a for a, _ in m], [b for _, b in m])
        report["steps"][step] = entry
    # R5: orientation average of R4 at the finest grid solved
    r4 = sorted((v for v in ours.values() if v.get("step") == "R4" and "C" in v), key=lambda r: r["n"])
    if r4:
        spread = projected_tangent_spread("R4")
        C = np.asarray(r4[-1]["C"])
        r5 = {"cell_projected_spread": spread, "from_grid": r4[-1]["n"], "cases": []}
        for fwhm in PATANWALA["fwhm_deg"]:
            s_meas = fwhm / 2.355
            extra = np.sqrt(max(0.0, s_meas**2 - spread["sd_gauss_equiv_deg"] ** 2))
            r5["cases"].append({"fwhm_deg": fwhm, "s_measured_deg": s_meas, "s_added_deg": float(extra),
                                "e1_added": orientation_average(C, float(extra)),
                                "e1_all_as_misalignment": orientation_average(C, s_meas)})
        report["R5"] = r5
    finite = {}
    for path in sorted((SRC / "mg").glob("*_finite.json")):
        f = json.loads(path.read_text())
        finite[f["field"]] = {k: {"tangent_first": f[k]["tangent"][0], "tangent_last": f[k]["tangent"][-1],
                                  "change": f[k]["tangent"][-1] / f[k]["tangent"][0] - 1.0,
                                  "tangent": f[k]["tangent"], "strain": f[k]["strain"]}
                              for k in ("small", "finite")}
        finite[f["field"]]["max_strain"] = f["max_strain"]
    report["C3_finite_strain"] = finite
    report["measured_printed"] = measured_lineup()
    report["w_matching_xrd"] = {f"fwhm_{f:g}": w_for_spread(f / 2.355) for f in PATANWALA["fwhm_deg"]}
    effective = {}
    for step, entry in report["steps"].items():
        lim = entry["ours"].get("limit")
        rows = entry["ours_rows"]
        if lim is None and len(rows) == 1:
            lim = rows[0]["e1"]           # single grid (R4s): the n = 40 value, not a limit
        if lim is not None and not step.startswith("H"):
            vf = rows[-1]["vf_outer"]
            effective[step] = {"e1_limit": lim, "vf": vf, "e_t": eff_tube(lim, vf, PLA[0])}
        if step.startswith("H") and lim is not None:
            vf = rows[-1]["vf_outer"]
            effective[step] = {"e1_limit": lim, "vf": vf, "e_t": eff_tube(lim, vf, EPOXY[0]),
                               "handlin_e_t": eff_tube(HANDLIN["e1_measured"], HANDLIN["vf"], HANDLIN["e_matrix"]),
                               "ratio_to_measured_e1": lim / HANDLIN["e1_measured"]}
    report["effective_tube_modulus"] = effective
    lineup = {}
    for path in sorted(SRC.glob("*_g*_n*.json")):
        row = json.loads(path.read_text())
        keys = ("e1", "e2", "vf_outer", "vf_wall", "n_tubes", "geometry", "target_vf",
                "iterations", "residual", "converged", "seconds", "commit")
        lineup[path.stem] = {k: row.get(k) for k in keys}
    report["lineup_measured"] = {
        "note": "M18/M10: Handlin et al. 2013 Table I inverted, Ex 6.43 GPa at 17.9% and 4.65 at 9.8%; "
                "P/Pl/Ph: printed PLA at w 0.065/0.053/0.081 against Patanwala's 51.6 GPa slope. "
                "Calibration on M18, blind M10 and P at G_LT 1.0.",
        "handlin_ex_table1": {"0": 3.07, "3.9": 3.19, "5.8": 3.80, "9.8": 4.65, "11.0": 4.59, "17.9": 6.43},
        "cells": lineup}
    report["sources"] = {"handlin": HANDLIN, "patanwala": PATANWALA}
    OUT.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: (v["ours"].get("limit"), v["ours"]["values"]) for k, v in report["steps"].items()}, indent=1))


if __name__ == "__main__":
    main()
