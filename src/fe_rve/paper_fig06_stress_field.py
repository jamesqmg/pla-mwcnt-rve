"""Paper figure F06: von Mises stress on the nanotube lattice at w = 0.2.

The 3D scene is rendered by render_wavy_stress_atomistic.py, which the interactive explorer
also imports and so keeps its name. This script takes its print variant (white ground,
twelve discrete bands, 3200 px wide) WITHOUT the renderer's own colour bar, trims the empty
margin, and draws the bar with Matplotlib in the house style, at the 4.7 in the figure is
placed at (it was full width until 2026-10-08; made smaller on review). Until 2026-10-07 the bar was
the renderer's, in a sans-serif face that matched no other figure in the paper.

Run:  PYTHONPATH=. python -m src.fe_rve.paper_fig06_stress_field
Output: figures/out/F06-stress-field.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from figures.style import PEJ_STYLE, apply_style, field_cmap, fs
from src.fe_rve.render_wavy_stress_atomistic import PAPER_BANDS
from src.fe_rve.render_wavy_stress_atomistic import main as render

OUT_DIR = Path(__file__).parents[2] / "figures" / "out"
SCRATCH = Path(__file__).parents[2] / "cache"
FIG_W_IN = 4.7          # placed width in the manuscript; three quarters of the text block
SCENE_SHARE = 0.84      # of the figure width; the rest holds the colour bar
MARGIN_PX = 24          # white kept around the trimmed scene
DPI = 600               # 2820 px at the placed width; the journal asks 500 for combinations


def _trim(img: np.ndarray) -> np.ndarray:
    """Cut the empty white border the renderer leaves around the cell."""
    ink = (img[..., :3] < 0.985).any(axis=2)
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    top, bottom = max(rows[0] - MARGIN_PX, 0), rows[-1] + MARGIN_PX
    left, right = max(cols[0] - MARGIN_PX, 0), cols[-1] + MARGIN_PX
    return img[top:bottom, left:right]


def main() -> None:
    scene = SCRATCH / "_f06_scene.png"
    vmax = render(paper=True, scalar_bar=False, out=scene)
    img = _trim(mpimg.imread(scene))

    apply_style(**PEJ_STYLE)
    scene_w = FIG_W_IN * SCENE_SHARE
    fig = plt.figure(figsize=(FIG_W_IN, scene_w * img.shape[0] / img.shape[1]))
    ax = fig.add_axes((0.0, 0.0, SCENE_SHARE, 1.0))
    ax.imshow(img)
    ax.axis("off")

    cax = fig.add_axes((SCENE_SHARE + 0.03, 0.25, 0.026, 0.50))
    bar = fig.colorbar(ScalarMappable(Normalize(0.0, vmax), field_cmap().resampled(PAPER_BANDS)),
                       cax=cax, ticks=[*range(int(vmax) + 1), vmax])
    bar.ax.set_yticklabels([*(str(v) for v in range(int(vmax) + 1)), f"{vmax:.1f}"])
    bar.set_label("von Mises stress (GPa)", fontsize=fs("axis_label", "axis"))
    bar.ax.tick_params(labelsize=fs("tick", "axis"), direction="in")
    bar.ax.minorticks_off()

    out = OUT_DIR / "F06-stress-field.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    scene.unlink()
    print(f"Wrote: {out}  (scale 0 to {vmax:.2f} GPa)")


if __name__ == "__main__":
    main()
