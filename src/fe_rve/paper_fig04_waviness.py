"""Fig 7 (waviness) -- FFT/atomistic rebuild (2026-07-19).

Supersedes generate_fig7_waviness_3d.py's framing. The FFT spectral homogenization
(sec 17) CONVERGED the wavy absolute moduli that voxel-FE could not, so the old
"direction-only, no wavy-absolute number" caveat is LIFTED. Two registers:
  - Top row (geometry): atomistic MWCNT small-multiples w = 0/0.1/0.2/0.3 (paper
    track -- white bg, graphite atoms, library-default colors, no gold).
  - Bottom row (trend): FFT-converged axial E1(w) (petrol) + transverse E2(w) (gold),
    read from results/rve_fft_ensemble.json (Willot, n=40, Vf~0.07).

Writes a NEW file (fig7-waviness-fft.png); leaves the legacy fig7-waviness-3d.png
untouched for side-by-side comparison.

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig04_waviness
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

from figures.style import C, PAGE_FULL_W, PEJ_STYLE, apply_style, fs, label_panel
from src.fe_rve.mwcnt_atomistic import place_mwcnt_cell

ROOT = Path(__file__).parents[2]
FFT_JSON = ROOT / "results" / "rve_fft_ensemble.json"
OUT_DIR = Path(__file__).parents[2] / "figures" / "out"
SCRATCH = Path(__file__).parents[2] / "cache"
W_VALUES = [0.0, 0.1, 0.2, 0.3]
# Bradshaw, Fisher & Brinson 2003, Fig. 9 (aligned, E_NT/E_M = 400, lambda/d = 100, 10%
# volume fraction): E33/E_M of their numerical strain-concentration-tensor model, the
# solid curve, is about 15.1, 4.1 and 2.8 at a/lambda = 0.1, 0.2, 0.3 against 40.5 straight.
# Re-read from the PDF at 260 dpi on 2026-10-06, good to about one unit of E33/E_M.
# The values used until then (0.48, 0.22, 0.09) had been read off the DASHED curve, which
# is the effective-reinforcing-modulus model of the companion paper, not this one.
# See _archive/docs/benchmark-currency-2026-10-06.md.
BRADSHAW_W = (0.1, 0.2, 0.3)
BRADSHAW_RETENTION = (15.1 / 40.5, 4.1 / 40.5, 2.8 / 40.5)
# Stein & Wardle 2016 (AIAA 2016-0151, arXiv:1712.06185), Sec. III and Fig. 4a: aligned
# ~8 nm MWCNTs, Y ~ 1 TPa, matrix ~3.1 GPa, tube shear modulus ~3.1 GPa, same w = a/lambda.
# Text: "a 100x drop in E_cnt at w >~ 0.10 (E_cnt ~ 10 GPa), and 200x drop at w >~ 0.20".
# Their model was matched to measured composite moduli (Handlin et al. 2013). Read from
# the PDF on 2026-10-06; see _archive/docs/benchmark-currency-2026-10-06.md.
# Values are read from their Fig. 4a, not their text, since 2026-10-08: the figure gives
# about 13, 5 and 3 GPa, and the text's "5 GPa at w = 0.30" disagrees with it.
STEIN_W = (0.1, 0.2, 0.3)
STEIN_E_CNT = (13.0, 5.0, 3.0)   # GPa, effective tube modulus
E_MATRIX = 3.023                 # GPa, neat PLA, as solved
ATOM = "#5a616b"       # graphite, readable on white (paper track)
BOND = "#2f343a"
BOX_COLOR = "gray"
CELL_CENTERS = [(-22, -13), (22, -13), (0, 22)]   # 3 fibers in the transverse plane
WAVE_ANGLES = np.deg2rad([-38.0, 5.0, 42.0])      # per-fiber oscillation planes


def _render_atomistic_w(w: float, out_path: Path) -> None:
    """A few atomistic MWCNTs at waviness w inside a wireframe RVE box, angled to
    the side so the waviness reads (paper track: white bg, graphite, no gold)."""
    # Each fiber gets its OWN oscillation plane, as in the solve geometry
    # (generate_wavy_fiber_geometry draws wave_dir per fiber). For this 3-tube
    # schematic the planes are set explicitly rather than drawn uniformly: a
    # uniform draw can land two tubes edge-on to the camera, which foreshortens
    # their waviness and makes a high-w panel read milder than a low-w one. These
    # three are spread ~40 deg apart and kept near the viewing plane, so the
    # panels stay comparable across w. Presentational only -- the solved geometry
    # this figure reports (panels e, f) samples wave_dir uniformly.
    tubes, bounds = place_mwcnt_cell(CELL_CENTERS, length=28, waviness=w, n_waves=2.0,
                                     wave_angles=WAVE_ANGLES)
    p = pv.Plotter(off_screen=True, window_size=(1050, 1150))
    p.set_background("white")
    p.add_mesh(pv.Box(bounds=bounds), style="wireframe", color=BOX_COLOR,
               opacity=0.5, line_width=2)
    for pos, bonds in tubes:
        cloud = pv.PolyData(pos)
        sph = cloud.glyph(scale=False, orient=False,
                          geom=pv.Sphere(radius=0.42, theta_resolution=14, phi_resolution=14))
        p.add_mesh(sph, color=ATOM, specular=0.35, specular_power=15,
                   smooth_shading=True, ambient=0.35, diffuse=0.75)
        lines = np.hstack([np.full((len(bonds), 1), 2), bonds]).ravel()
        p.add_mesh(pv.PolyData(pos, lines=lines).tube(radius=0.1, n_sides=6), color=BOND)
    p.add_light(pv.Light(position=(-0.5, 1, 0.8), color="white", intensity=0.5))
    # angled view: look at the x-z (wave) plane, then turn to the side + tilt
    p.camera_position = "xz"
    p.camera.azimuth = 28
    p.camera.elevation = 12
    p.reset_camera()
    p.camera.zoom(1.2)
    p.screenshot(str(out_path))
    p.close()


def main() -> None:
    sweep = json.loads(FFT_JSON.read_text())["waviness_sweep"]
    w_arr = np.array(W_VALUES)
    e1 = np.array([sweep[f"{w:.2f}"]["e1"] for w in W_VALUES])
    vf = np.array([sweep[f"{w:.2f}"]["vf"] for w in W_VALUES])
    # Effective tube modulus by the rule of mixtures, the relation Stein & Wardle use to
    # go the other way (their Eq. 2c), so the two are the same quantity.
    e_tube = (e1 - (1.0 - vf) * E_MATRIX) / vf
    for w, et in zip(W_VALUES, e_tube, strict=True):
        print(f"w = {w:g}: effective tube modulus {et:7.1f} GPa")
    knock = np.array([sweep[f"{w:.2f}"]["knockdown"] for w in W_VALUES])

    tmp = []
    for w in W_VALUES:
        pth = SCRATCH / f"_fig7fft_w{w}.png"
        _render_atomistic_w(w, pth)
        tmp.append(pth)

    apply_style(**PEJ_STYLE)
    fig = plt.figure(figsize=(PAGE_FULL_W, 4.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.74, 1.0], hspace=0.26,
                             bottom=0.10, top=0.95, left=0.09, right=0.985)
    gtop = outer[0].subgridspec(1, 4, wspace=0.10)
    gbot = outer[1].subgridspec(1, 2, wspace=0.30)

    for i, (w, png) in enumerate(zip(W_VALUES, tmp, strict=True)):
        ax = fig.add_subplot(gtop[0, i])
        ax.imshow(mpimg.imread(png))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        label_panel(ax, "abcd"[i], title=f"$w = {w:g}$")

    ours = dict(color=C["cat_black"], marker="o", markersize=4.5, lw=1.2)
    ax1 = fig.add_subplot(gbot[0, 0])
    ax1.plot(w_arr, knock, label=r"this work, $\lambda/d = 4$", **ours)
    ax1.plot(BRADSHAW_W, BRADSHAW_RETENTION, "s", color=C["cat_blue"], markersize=6,
             markerfacecolor="none", markeredgewidth=1.1,
             label="Bradshaw et al. (2003),\n" r"$\lambda/d = 100$")
    ax1.set_xlabel(r"waviness $w = a/\lambda$")
    ax1.set_ylabel(r"composite retention $E_1(w)\,/\,E_1(0)$")
    ax1.set_ylim(0, 1.06)
    ax1.legend(loc="upper right", frameon=False, fontsize=fs("legend"))
    label_panel(ax1, "e", title="Against a solid-tube model")

    ax2 = fig.add_subplot(gbot[0, 1])
    ax2.plot(w_arr, e_tube, **ours)
    ax2.plot(STEIN_W, STEIN_E_CNT, "D", color=C["cat_red"], markersize=5.5,
             markerfacecolor="none", markeredgewidth=1.1)
    # labelled on the plot: a legend marker here would read as a third data point
    ax2.text(0.125, 800, "this work,\nsolid isotropic tube", fontsize=fs("legend"),
             color=C["cat_black"], ha="left", va="center")
    ax2.text(0.125, 24, "Stein and Wardle (2016),\nshear-compliant tube", fontsize=fs("legend"),
             color=C["cat_red"], ha="left", va="center")
    ax2.set_yscale("log")
    ax2.set_ylim(2, 3000)
    ax2.set_yticks((10, 100, 1000), labels=("10", "100", "1000"))
    ax2.set_xlabel(r"waviness $w = a/\lambda$")
    ax2.set_ylabel("effective tube modulus (GPa)")
    label_panel(ax2, "f", title="Against a model matched to measurement")


    out = OUT_DIR / "F04-waviness.png"
    fig.savefig(str(out), dpi=600, bbox_inches=None)
    plt.close(fig)
    print(f"Wrote: {out}")
    for pth in tmp:
        pth.unlink()


if __name__ == "__main__":
    main()
