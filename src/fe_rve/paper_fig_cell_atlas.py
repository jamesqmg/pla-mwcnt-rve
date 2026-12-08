"""The cell atlas: the cells the ICMEM paper actually solved, on one page. No solving.

Each cube is rebuilt from the solve's own generator and seed and drawn as a three-face isometric
view: the phase at every pixel of the three visible faces, from the distance to the nearest
centreline, with the same periodic images and the same radii as the solve. The tube axis is
vertical, so it lies in the two side faces and the top face shows the cross-sections.

The cells are periodic, so the origin is free: it is moved so that each side face is cut through the
tube that stays closest to that plane, and the waviness shows there. This is the same microstructure,
with the same modulus, as the one solved. Numbers are read from the tables of
docs/results-icmem2.md and are the ones the paper quotes: E1 at the solved grid in rows (a) and
(b), the mesh limits of the build-up table in row (c). A cell whose family is not frozen has none.

Do not put "spike" in the command line that runs this: the solve queues count it as a solver.

Run:    PYTHONPATH=. python -m src.fe_rve.paper_fig_cell_atlas            (cells only, F00-cell-atlas)
Merged: PYTHONPATH=. python -m src.fe_rve.paper_fig_cell_atlas --merged   (straight tubes above the cells,
        F02-straight-and-cells; the paper's Fig. 2 since 2026-12-03)
Check:  PYTHONPATH=. python -m src.fe_rve.paper_fig_cell_atlas --check   (one V_f per row against the solve)
Output: figures/out/F00-cell-atlas.{png,pdf}
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D
from scipy.spatial import cKDTree

from figures.style import C, PEJ_STYLE, apply_style, fs
from src.fe_rve.generate_fig_icmem import draw_verification
from src.fe_rve.generate_fig_icmem2 import FROZEN, table
from src.fe_rve.spike_icmem2_jobs import build, jobs
from src.fe_rve.spike_icmem2_lanec import INNER, SHELL_T, STEPS, build_cell
from src.uq.rve_fft import voxelize_wavy_fibers
from src.uq.rve_realistic_geometry import TubeCell, _nearest_segment, _segments, cell_from_wavy, voxelize_tubes

ROOT = Path(__file__).parents[2]
OUT = ROOT / "figures" / "out"
CACHE = ROOT / "cache" / "cell_atlas"   # rebuilt cells; delete to rebuild from the generators
PIX_PER_D, SUB = 16, 3                     # face pixels per tube diameter, antialiasing samples a side
MATRIX, WALL, SHELL, EDGE = C["steel_200"], C["steel_800"], C["accent"], C["ink"]
SHADE = {"top": 1.0, "left": 0.95, "right": 0.86}
SCALE = 0.041                              # inches per tube diameter of a 12 d cube
# The two wavelength cells are drawn smaller, so that the 50 d bar is as tall as a cube.
SMALL = (2 * 12 + 2 * 12) / (2 * 12 + 2 * 50)
WIDTH = 5.72
MERGED_SCALE = 0.026                       # cubes of the merged figure
SIZE = 7.5                                 # pt, tags and numbers


@dataclass(frozen=True)
class Cube:
    tag: str
    number: str                            # "" when the family is not frozen
    source: tuple[str, str]                # ("job", id) for, ("step", name) for
    shrink: float = 1.0                    # drawn at SCALE * shrink


# ---------------------------------------------------------------- numbers (the results record only)

def quoted(cell: str) -> str:
    """The value of a table entry without its bold marks and its remark."""
    return re.split(r",| \(", cell.replace("*", ""))[0].strip()


def rows_of_the_atlas() -> list[tuple[str, str, list[Cube]]]:
    sweep = {r[0]: r[1] for r in table("10.3")}                        # w -> E1
    one = {(r[0], r[1]): r[2] for r in table("10.7")}                  # (lambda/d, w) -> E1, seed 2026
    seeds = {r[0]: f"{float(r[1]):.2f}" for r in table("10.15", 3)}    # seed -> E1
    limit = {r[0]: quoted(r[4]) for r in table("10.12", 1)}            # step -> mesh limit, as in the paper
    lineup = {r[0].split()[0]: quoted(r[3]) for r in table("10.12", 2)}   # H4 -> limit over both codes
    measured = re.search(r"measured ([\d.]+) GPa at 18%", FROZEN.read_text()).group(1)
    spread = re.search(r"CoV 0: E1 ([\d.]+) GPa.*?CoV 0\.45: E1 ([\d.]+) GPa", FROZEN.read_text(), flags=re.S)
    cov0, cov45 = spread.group(1), spread.group(2)                      # 10.13, seed 5000, 40 voxels

    def job(tag, number, job_id, shrink=1.0):
        return Cube(tag, number, ("job", job_id), shrink)

    return [
        ("a", "Amplitude,\nthen wavelength", [
            job("$w$ = 0.1", sweep["0.1"], "wsweep__w0.1"),
            job("$w$ = 0.2", sweep["0.2"], "wsweep__w0.2"),
            job("$w$ = 0.3, folded tubes", sweep["0.3"], "wsweep__w0.3"),
            job("$\\lambda/d$ = 12", one["12", "0.2"], "onewave__l12_w0.2_s2026", SMALL),
            job("$\\lambda/d$ = 50", one["50", "0.2"], "onewave__l50_w0.2_s2026", SMALL)]),
        ("b", "Arrangement,\nthen spread\nof waviness", [
            job("median seed", seeds["2034"], "ens__s2034"),
            job("stiffest seed", seeds["2030"], "ens__s2030"),
            job("$\\lambda/d$ = 12, CoV 0", cov0, "disp__s5000_cov0.0"),
            job("$\\lambda/d$ = 12, CoV 0.45", cov45, "disp__s5000_cov0.45")]),
        ("c", "Realistic\ntube", [
            Cube("R0 solid", limit["R0"], ("step", "R0")),
            Cube("R1 irregular", limit["R1"], ("step", "R1")),
            Cube("R2, R3 hollow\n(R3: soft in shear)", f"R2: {limit['R2']}\nR3: {limit['R3']}", ("step", "R2")),
            Cube("R4 interphase", limit["R4"], ("step", "R4")),
            Cube("Handlin cell\n(aligned CNT/epoxy)", f"{lineup['H4']}\n(measured {measured})", ("step", "H4"))]),
    ]


# ---------------------------------------------------------------- the same cell that was solved

def cell_of(cube: Cube) -> tuple[TubeCell, float, float]:
    """(centrelines, radius of the hollow core, thickness of the interphase). Tube placement is the
    solve's own pure-Python generator and takes minutes for the long cells, hence the cache."""
    kind, key = cube.source
    path = CACHE / f"{kind}-{key}.pkl"
    if path.exists():
        cell = pickle.loads(path.read_bytes())
    else:
        if kind == "step":
            cell = build_cell(key)[0]
        else:
            cell = cell_from_wavy(build(next(j for j in jobs() if j["id"] == key))[0])
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(cell))
        print(f"built {key}", flush=True)
    cfg = STEPS[key] if kind == "step" else {"hollow": False, "shell": None}
    return cell, INNER if cfg["hollow"] else 0.0, SHELL_T if cfg["shell"] is not None else 0.0


def face_images(cell: TubeCell, inner: float, shell: float) -> dict[str, tuple[np.ndarray, float, float]]:
    """RGB of the three visible faces: top z = Lz, left y = 0, right x = Lx."""
    A, B = _segments(cell)
    tree = cKDTree(0.5 * (A + B))
    half = 0.5 * float(np.linalg.norm(B - A, axis=1).max())
    L, H = cell.domain_size, cell.axial_length
    colours = np.array([to_rgb(MATRIX), to_rgb(WALL), to_rgb(SHELL), to_rgb(MATRIX)])  # the core is matrix
    faces = {"top": (L, L, lambda s, t: (s, t, np.full_like(s, H))),
             "left": (L, H, lambda s, t: (s, np.zeros_like(s), t)),
             "right": (L, H, lambda s, t: (np.full_like(s, L), s, t))}
    out = {}
    for name, (a, b, point) in faces.items():
        ns, nt = round(a * PIX_PER_D), round(b * PIX_PER_D)
        s, t = np.meshgrid((np.arange(ns * SUB) + 0.5) * a / (ns * SUB), (np.arange(nt * SUB) + 0.5) * b / (nt * SUB))
        pts = np.stack(point(s.ravel(), t.ravel()), axis=1)
        dist = np.concatenate([_nearest_segment(pts[i:i + 200_000], A, B, tree, half, cell.radius + shell)[0]
                               for i in range(0, len(pts), 200_000)])
        phase = np.select([dist <= inner, dist <= cell.radius, dist <= cell.radius + shell], [3, 1, 2], 0)
        if inner == 0.0:
            phase[phase == 3] = 1          # a solid tube: the centreline itself is wall
        rgb = colours[phase].reshape(nt, SUB, ns, SUB, 3).mean(axis=(1, 3))
        out[name] = (np.clip(rgb * SHADE[name], 0, 1), a, b)
    return out


def moved_origin(cell: TubeCell) -> TubeCell:
    """The same periodic cell with its origin on the tube flattest in y (shows on the left face y = 0)
    and on the tube flattest in x (shows on the right face x = L)."""
    ta = [i for i in range(3) if i != cell.axis]
    L = cell.domain_size
    origin = {i: min(cell.polylines, key=lambda q: np.std(q[:, i]))[:, i].mean() for i in ta}
    polys = []
    for poly in cell.polylines:
        q = poly.copy()
        for i in ta:
            q[:, i] -= origin[i]
            q[:, i] -= np.floor(q[:, i].mean() / L) * L
        polys.append(q)
    return TubeCell(polylines=tuple(polys), domain_size=L, axial_length=cell.axial_length, axis=cell.axis,
                    radius=cell.radius)


# ---------------------------------------------------------------- isometric drawing

def project(x: float, y: float, z: float) -> tuple[float, float]:
    """Orthographic isometric, seen from +x, -y, above."""
    return (x + y) / np.sqrt(2.0), (-x + y + 2.0 * z) / np.sqrt(6.0)


def size_of(cell: TubeCell, scale: float) -> tuple[float, float]:
    L, H = cell.domain_size, cell.axial_length
    return 2 * L / np.sqrt(2.0) * scale, (2 * L + 2 * H) / np.sqrt(6.0) * scale


def draw_cube(ax, cell: TubeCell, images: dict, x0: float, y0: float, scale: float) -> None:
    """Draw with the cube's bounding box starting at (x0, y0), in inches."""
    L, H = cell.domain_size, cell.axial_length
    shift = (x0, y0 + L / np.sqrt(6.0) * scale)
    frames = {"top": ((0, 0, H), (1, 0, 0), (0, 1, 0)),
              "left": ((0, 0, 0), (1, 0, 0), (0, 0, 1)),
              "right": ((L, 0, 0), (0, 1, 0), (0, 0, 1))}
    for name, (origin, es, et) in frames.items():
        rgb, a, b = images[name]
        o, s, t = (np.array(project(*v)) * scale for v in (origin, es, et))
        affine = Affine2D(np.array([[s[0], t[0], o[0] + shift[0]], [s[1], t[1], o[1] + shift[1]], [0, 0, 1]]))
        rgba = np.dstack([rgb, np.ones(rgb.shape[:2])])   # outside the parallelogram stays transparent
        ax.imshow(rgba, origin="lower", extent=(0, a, 0, b), transform=affine + ax.transData,
                  interpolation="antialiased", aspect="auto", zorder=1)
        corners = [o + shift, o + s * a + shift, o + s * a + t * b + shift, o + t * b + shift]
        ax.add_patch(Polygon(corners, closed=True, fill=False, ec=EDGE, lw=0.5, zorder=2))


def inset(ax, x: float, y: float) -> None:
    """One tube cross-section enlarged (4 times the cubes at their full scale): solid, hollow, coated."""
    r = 4 * 0.5 * 0.041
    outer = r * (0.5 + SHELL_T) / 0.5
    step = 2 * outer + 0.065
    ax.add_patch(FancyBboxPatch((x, y), 2 * step + 2 * outer + 0.05, 2 * outer + 0.05,
                                boxstyle="round,pad=0,rounding_size=0.03", fc=MATRIX, ec="none"))
    cy = y + outer + 0.025
    for k in range(3):
        cx = x + 0.025 + outer + k * step
        if k == 2:
            ax.add_patch(Circle((cx, cy), outer, fc=SHELL, ec="none"))
        ax.add_patch(Circle((cx, cy), r, fc=WALL, ec="none"))
        if k:
            ax.add_patch(Circle((cx, cy), r * INNER / 0.5, fc="white", ec="none"))
        if k < 2:
            ax.annotate("", xy=(cx + step - outer - 0.008, cy), xytext=(cx + outer + 0.008, cy),
                        arrowprops=dict(arrowstyle="-|>", color=C["dark"], lw=0.6, mutation_scale=5,
                                        shrinkA=0, shrinkB=0))
    ax.text(x, y - 0.02, "tube section, enlarged", fontsize=7, ha="left", va="top")


def main(merged: bool = False, size: float | None = None) -> None:
    """merged: the straight-tube panels (a), (b) on top, the three cube rows as (c) to (e), cubes smaller;
    all text keeps its size, and the file is placed at the width it is saved at."""
    scale0 = size or (MERGED_SCALE if merged else SCALE)
    top_h = (1.62 if scale0 >= 0.029 else 1.45) if merged else 0.0
    atlas = rows_of_the_atlas()
    if merged:
        atlas = [({"a": "c", "b": "d", "c": "e"}[letter], name, cubes) for letter, name, cubes in atlas]
    built = [[(moved_origin(cell), inner, shell) for cell, inner, shell in map(cell_of, cubes)]
             for *_, cubes in atlas]
    apply_style(**PEJ_STYLE)               # the serif of the other figures
    plt.rcParams["savefig.dpi"] = 400

    label_w, line, gap = 0.93, 0.128, 0.05
    layout = []                            # per row: head, number and foot heights, tallest cube
    for (letter, _, cubes), row in zip(atlas, built):
        head = max(c.tag.count("\n") + 1 for c in cubes) + (1.3 if cubes is atlas[0][2] else 0)
        numbers = max(c.number.count("\n") + 1 for c in cubes)
        foot = 1 if cubes is atlas[0][2] else 0
        tall = max(size_of(cell, scale0 * c.shrink)[1] for c, (cell, *_) in zip(cubes, row))
        if merged and cubes is atlas[2][2]:
            tall = max(tall, 0.66)          # room for the row label, the inset and the E1 label
        layout.append((head * line, numbers * line, foot * line, tall))
    heights = [head + tall + numbers + foot + gap for head, numbers, foot, tall in layout]
    total = sum(heights) + top_h
    fig = plt.figure(figsize=(WIDTH, total))
    if merged:
        ax1 = fig.add_axes((0.62 / WIDTH, (total - top_h + 0.42) / total, 2.05 / WIDTH, (top_h - 0.68) / total))
        ax2 = fig.add_axes((3.50 / WIDTH, (total - top_h + 0.42) / total, 2.05 / WIDTH, (top_h - 0.68) / total))
        draw_verification(ax1, ax2)
        shown = " ".join(t.get_text() for t in ax1.get_legend().get_texts())
        for model, r2, _ in table("10.17", 1):   # the R^2 in the legend are the frozen ones
            assert f"{model} ($R^2$ = {r2})" in shown, (model, r2, shown)
        ax1.set_ylim(0, 310)                   # head room, so the legend with R^2 clears the lines
        ax1.set_yticks((0, 50, 100, 150))
        ax1.set_ylabel(r"$E_1$ (GPa)")
        ax2.set_ylabel("deviation (%)")
        ax2.set_ylim(0.01, 60)                 # head room for the legend, above the Halpin-Tsai line
        ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=fs("annotation"), handlelength=1.6,
                   labelcolor="linecolor", columnspacing=1.0)
    top = total - top_h
    for (letter, name, cubes), row, height, (head_h, number_h, foot_h, tall) in zip(atlas, built, heights, layout):
        top -= height
        ax = fig.add_axes((0, top / total, 1, height / total))
        ax.set_axis_off()
        # the letter as style.label_panel sets it beside a title: STIX has no bold text face, only math bold
        ax.text(0.02, height - 0.19, rf"$\mathbf{{({letter})}}$", fontsize=fs("axis_label", "axis"),
                ha="left", va="bottom")
        y0 = foot_h + number_h + gap / 2
        ax.text(0.02, height - 0.24, name, fontsize=SIZE, va="top", ha="left", linespacing=1.25)
        value = "mesh limit" if cubes is atlas[2][2] else "solved grid"
        # two lines that end level with the numbers and rise into the empty label column
        ax.text(0.02, y0 - 0.02 - number_h, f"$E_1$ (GPa),\n{value}", fontsize=SIZE, va="bottom", ha="left",
                linespacing=1.15)
        # row (a): wider slots for the three cubes, narrower for the two small wavelength cells
        first = cubes is atlas[0][2]
        weights = [1.27, 1.27, 1.27, 1.0, 1.0] if first else [1.0] * len(cubes)
        edges = label_w + (WIDTH - label_w) * np.cumsum([0.0, *weights]) / sum(weights)
        centres = list((edges[:-1] + edges[1:]) / 2)
        for centre, cube, (cell, inner, shell) in zip(centres, cubes, row):
            scale = scale0 * cube.shrink
            w, h = size_of(cell, scale)
            draw_cube(ax, cell, face_images(cell, inner, shell), centre - w / 2, y0, scale)
            ax.text(centre, y0 + h + 0.012, cube.tag, ha="center", va="bottom", fontsize=SIZE, linespacing=1.1)
            if cube.number:
                ax.text(centre, y0 - 0.02, cube.number, ha="center", va="top", fontsize=SIZE, linespacing=1.15)
        if first:
            divider = edges[3]
            ax.plot([divider, divider], [foot_h + 0.02, height - 0.04], color=C["mid"], lw=0.6)
            for text, group, lo, hi in (("$\\lambda/d$ = 4", centres[:3], edges[0], edges[3]),
                                        ("$w$ = 0.2", centres[3:], edges[3], edges[5])):
                rule_y = y0 + tall + line + 0.03        # a rule says which cubes the header covers
                ax.plot([lo + 0.08, hi - 0.08], [rule_y, rule_y], color=C["mid"], lw=0.6)
                ax.text(np.mean(group), rule_y + 0.008, text, ha="center", va="bottom", fontsize=SIZE)
            ax.text(np.mean(centres[3:]), foot_h - 0.005, f"drawn at {SMALL:.2f}\u00d7 the scale", ha="center",
                    va="top", fontsize=7)
        if cubes is atlas[2][2]:
            inset(ax, 0.03, y0 + (0.07 if merged else 0.2))
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, height)
    out = OUT / ("F02-straight-and-cells" if merged else "F00-cell-atlas")
    if size:                                   # a trial cube size, never the paper's file
        out = ROOT / "cache" / "cell_atlas" / f"trial-{round(size * 1000)}"
    for ext in ("png", "pdf"):                 # no tight_layout: the panels are placed by hand
        fig.savefig(out.with_suffix(f".{ext}"))
        print(f"Wrote: {out.with_suffix('.' + ext)}")
    plt.close(fig)


# ---------------------------------------------------------------- is each cube the solved cell?

def check() -> None:
    """One cube per row: the volume fraction of the rebuilt cell on the solve's grid against the solve's log.

    Needs the solve logs: run the three jobs (spike_icmem2_jobs run <id>) and step R4 at n = 48
    (spike_icmem2_lanec run R4_n48) first; they write cache/icmem2 and cache/icmem2_lanec."""
    for job_id in ("wsweep__w0.3", "onewave__l4_w0.2_s2026", "ens__s2030"):
        job = next(j for j in jobs() if j["id"] == job_id)
        geom, n_xy, n_ax, _ = build(job)
        drawn = cell_of(Cube("", "", ("job", job_id)))[0]          # what the figure shows
        assert all(np.array_equal(a, b) for a, b in zip(drawn.polylines, cell_from_wavy(geom).polylines, strict=True))
        vf = voxelize_wavy_fibers(geom, n_xy, (3.023, 0.35), (1000.0, 0.2), supersample=job["ss"],
                                  n_axial=n_ax if geom.axial_size is not None else None, axial_images=True)[2]
        log = json.loads((ROOT / "cache" / "icmem2" / f"{job_id}.json").read_text())["vf_voxel"]
        print(f"{job_id}: V_f rebuilt {vf:.12f}, solve {log:.12f}")
        assert abs(vf - log) < 1e-12
    ph = voxelize_tubes(cell_of(Cube("", "", ("step", "R4")))[0], 48, n_axial=48, supersample=4, inner_radius=INNER,
                        shell_thickness=SHELL_T)
    log = json.loads((ROOT / "cache" / "icmem2_lanec" / "R4_n48.json").read_text())
    for key, value in (("vf_wall", ph.wall.mean()), ("vf_lumen", ph.lumen.mean()), ("vf_shell", ph.shell.mean())):
        print(f"R4_n48 {key}: rebuilt {value:.12f}, solve {log[key]:.12f}")
        assert abs(value - log[key]) < 1e-12


if __name__ == "__main__":
    trial = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--scale=")), None)
    check() if "--check" in sys.argv else main("--merged" in sys.argv, trial)
