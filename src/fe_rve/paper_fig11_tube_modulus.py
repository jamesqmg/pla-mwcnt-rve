"""Paper figure F11: effective tube modulus, the solid tube of this work against measurement.

Table 6 of the manuscript, drawn. Each published composite modulus is turned into the
effective modulus of the tube by the rule of mixtures,

    E_t = (E_c - (1 - V_f) E_m) / V_f,

the same Eq. (8) applied to the solved cells, and plotted against the volume fraction it
was measured at. The solid tube of this work is independent of volume fraction (Section
3.6), so it appears as horizontal lines, one per waviness.

Measured values, each read at the source PDF on 2026-10-07 (the cited sources):
  Mohammed et al. 2025, Table 3, printed PLA/MWCNT, 0 degree raster: 2189, 2452, 2605,
      2520 MPa at 0, 1, 3, 5 wt%. Tube density 2.4 g/cm3 as they report.
  da Silva et al. 2025, injection moulded: 3023 MPa neat, about 3.23 GPa at 4 phr. No tube
      density given, so 2.1 g/cm3 as in Table 1 of the manuscript.
  Handlin et al. 2013, Fig. 3a, aligned MWCNT and epoxy: 3.1 GPa neat, about 3.2 GPa at
      4 vol% and 6.4 GPa at 17.9 vol%. Only the two ends of their series are recorded.
  Patanwala et al. 2018, printed CNT-PLA at 0.5, 2.5 and 5 wt%: an initial slope
      dE/dVf = 51.6 GPa, tube density 1.8 and PLA density 1.2 g/cm3 as they assume. By
      Eq. (8) the tube modulus is the slope plus the neat modulus. Their text gives no neat
      modulus; 3 GPa is taken, which moves the value by less than 1 GPa. Drawn as a line
      across the loadings they tested, since a slope has no single volume fraction.

Solid-tube values are recomputed from results/rve_fft_ensemble.json (waviness_sweep).

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig11_tube_modulus
Output: figures/out/F11-tube-modulus.png and .pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures.style import C, PEJ_STYLE, apply_style, fs, save_figure

ROOT = Path(__file__).parents[2]
FFT_JSON = ROOT / "results" / "rve_fft_ensemble.json"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"

RHO_PLA = 1.24                       # g/cm3
E_MATRIX, E_TUBE_STRAIGHT = 3.023, 1000.0   # GPa, as solved
W_VALUES = (0.1, 0.2, 0.3)


def volume_fraction(weight_fraction: float, rho_tube: float) -> float:
    tube, matrix = weight_fraction / rho_tube, (1.0 - weight_fraction) / RHO_PLA
    return tube / (tube + matrix)


def tube_modulus(e_composite: float, e_matrix: float, vf: float) -> float:
    return (e_composite - (1.0 - vf) * e_matrix) / vf


def measured() -> list[tuple[str, str, str, list[tuple[float, float]]]]:
    """(label, marker, colour key, [(V_f, implied tube modulus in GPa)])."""
    mohammed = [(volume_fraction(w, 2.4), tube_modulus(e, 2.189, volume_fraction(w, 2.4)))
                for w, e in ((0.01, 2.452), (0.03, 2.605), (0.05, 2.520))]
    vf_ds = volume_fraction(4.0 / 104.0, 2.1)
    dasilva = [(vf_ds, tube_modulus(3.23, 3.023, vf_ds))]
    handlin = [(vf, tube_modulus(e, 3.1, vf)) for vf, e in ((0.04, 3.2), (0.179, 6.4))]
    return [
        ("printed PLA/MWCNT, Mohammed et al. (2025)", "o", "cat_red", mohammed),
        ("moulded PLA/MWCNT, da Silva et al. (2025)", "s", "cat_green", dasilva),
        ("aligned MWCNT and epoxy, Handlin et al. (2013)", "D", "cat_blue", handlin),
    ]


def solid_tube() -> dict[float, float]:
    sweep = json.loads(FFT_JSON.read_text())["waviness_sweep"]
    out = {}
    for w in W_VALUES:
        cell = sweep[f"{w:.2f}"]
        out[w] = tube_modulus(cell["e1"], E_MATRIX, cell["vf"])
    return out


def main() -> None:
    ours = solid_tube()
    apply_style(**PEJ_STYLE)
    fig, ax = plt.subplots(figsize=(4.4, 3.7))

    ax.axhline(E_TUBE_STRAIGHT, color=C["sub"], lw=0.9, ls=":")
    ax.text(0.29, E_TUBE_STRAIGHT * 1.12, "straight tube, rule of mixtures", ha="right",
            va="bottom", fontsize=fs("annotation"), color=C["sub"])
    for w, e_t in ours.items():
        ax.axhline(e_t, color=C["cat_black"], lw=1.1)
        ax.text(0.29, e_t * 1.12, rf"this work, $w = {w:g}$", ha="right", va="bottom",
                fontsize=fs("annotation"), color=C["cat_black"])
        print(f"solid tube, w = {w:g}: {e_t:6.1f} GPa")
    for label, marker, colour, pts in measured():
        vf, e_t = zip(*pts, strict=True)
        ax.plot(vf, e_t, marker=marker, color=C[colour], ls="none", markersize=5.5,
                markerfacecolor="white", markeredgewidth=1.2, label=label)
        for v, e in pts:
            print(f"{label:48s} V_f {v:.4f}: {e:5.1f} GPa")
    slope_vf = [(w / 1.8) / (w / 1.8 + (1.0 - w) / 1.2) for w in (0.005, 0.05)]
    e_slope = 51.6 + 3.0
    ax.plot(slope_vf, [e_slope, e_slope], color=C["cat_purple"], lw=1.6, solid_capstyle="butt",
            label="printed CNT-PLA, Patanwala et al. (2018), initial slope")
    print(f"{'Patanwala et al. (2018), initial slope':48s} V_f {slope_vf[0]:.4f} to {slope_vf[1]:.4f}: {e_slope:5.1f} GPa")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.003, 0.3)
    ax.set_ylim(3, 2500)
    ax.set_xticks((0.005, 0.01, 0.02, 0.05, 0.1, 0.2),
                  labels=("0.005", "0.01", "0.02", "0.05", "0.1", "0.2"))
    ax.set_yticks((10, 100, 1000), labels=("10", "100", "1000"))
    ax.set_xlabel(r"volume fraction $V_f$")
    ax.set_ylabel(r"effective tube modulus $E_t$ (GPa)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=fs("annotation"), handletextpad=0.3)
    save_figure(fig, OUT_DIR / "F11-tube-modulus", formats=("png", "pdf"))


if __name__ == "__main__":
    main()
