"""Cells for the realism build-up of the Tier 3 model (ICMEM round 2, in our own code.

The solver of record voxelises sinusoidal, solid, isotropic tubes. This module carries the same
tubes, and the realistic ones, as plain periodic centreline polylines, and voxelises them into the
phase fractions that a full-stiffness solve needs:

- wall:   the tube material between the lumen radius and the outer radius;
- lumen:  the hollow core of a multi-walled tube (inner radius > 0);
- shell:  an interphase of given thickness around each tube;
- tangent: one unit tube tangent per voxel (the wall-weighted mean over its sub-points), so a
  transversely isotropic wall can be turned to follow the tube.

The sub-point rule is that of voxelize_wavy_fibers in rve_fft.py (supersample^3 points at the
same offsets, exact point-to-segment distances), so a solid sinusoidal cell gives exactly the
frozen fraction field; every cell here repeats the tubes across all six faces (axial_images=True).

Random centrelines (R1). An aligned tube that wanders: the two transverse slopes dx/dz and dy/dz
are independent periodic Gaussian series over the cell length L, with a Lorentzian spectrum
S(k) proportional to 1 / (1 + (k P)^2), whose slope correlation decays as exp(-|dz| / P) (the
small-angle, aligned analogue of a worm-like chain of persistence P), truncated at wavelengths
below lambda_min. Each tube's slopes are scaled so its tortuosity (arc length over L) hits a
target, and a tube whose smallest centreline radius of curvature falls below the tube radius
(a fold) is redrawn. The idea of tubes generated as random lateral excursions along an aligned
axis follows the stochastic morphology of Stein, Lewis and Wardle (2015, Nanoscale 7:19426).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from src.uq.rve_wavy_geometry import WavyFiberGeometry, _fibers_overlap, fiber_polyline


@dataclass(frozen=True)
class TubeCell:
    """Periodic cell of tube centrelines. Each polyline runs along `axis` from 0 to axial_length,
    sampled at the same axial stations, and ends where it starts (transversely)."""

    polylines: tuple[np.ndarray, ...]
    domain_size: float            # transverse edge
    axial_length: float
    axis: int = 2
    radius: float = 0.5


@dataclass(frozen=True)
class VoxelPhases:
    wall: np.ndarray       # fraction of each voxel in tube wall
    lumen: np.ndarray      # fraction in the hollow core
    shell: np.ndarray      # fraction in the interphase shell
    tangent: np.ndarray    # (3, *shape) unit tube tangent (e_axis where there is no wall)
    voxel_edge: float


def cell_from_wavy(geom: WavyFiberGeometry) -> TubeCell:
    """The sinusoidal cell of the solver of record as centreline polylines."""
    length = geom.axial_length
    polys = tuple(fiber_polyline(f, length, geom.n_samples) for f in geom.fibers)
    return TubeCell(polylines=polys, domain_size=geom.domain_size, axial_length=length,
                    axis=geom.axis, radius=geom.radius)


def tortuosity(poly: np.ndarray) -> float:
    """Arc length of a polyline over its axial extent (the last coordinate column is not assumed)."""
    seg = np.diff(poly, axis=0)
    span = np.abs(poly[-1] - poly[0]).max()
    return float(np.linalg.norm(seg, axis=1).sum() / span)


def min_curvature_radius(poly: np.ndarray) -> float:
    """Smallest circumradius of consecutive point triplets of a polyline."""
    a, b, c = poly[:-2], poly[1:-1], poly[2:]
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    cross = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    with np.errstate(divide="ignore"):
        R = ab * bc * ca / (2.0 * cross)
    return float(np.min(R))


def _slope_series(rng: np.random.Generator, length: float, persistence: float, lambda_min: float,
                  lambda_max: float | None = None):
    """Fourier coefficients (modes m, a_m, b_m for each of two transverse slopes). Modes have
    wavelengths length / m between lambda_min and lambda_max (default: the cell length)."""
    m_max = int(np.floor(length / lambda_min + 1e-9))
    m_min = 1 if lambda_max is None else int(np.ceil(length / lambda_max - 1e-9))
    if m_max < max(1, m_min):
        raise ValueError("no admissible mode between lambda_min and lambda_max")
    m = np.arange(max(1, m_min), m_max + 1)
    sd = 1.0 / np.sqrt(1.0 + (2.0 * np.pi * m * persistence / length) ** 2)
    a = rng.normal(size=(2, len(m))) * sd
    b = rng.normal(size=(2, len(m))) * sd
    return m, a, b


def _evaluate(m, a, b, length: float, z: np.ndarray, scale: float):
    """Slopes, their derivatives and the displacements at z (each (2, len(z)))."""
    k = 2.0 * np.pi * m / length
    ph = np.outer(k, z)
    cos, sin = np.cos(ph), np.sin(ph)
    s = scale * (a @ cos + b @ sin)
    ds = scale * ((-a * k) @ sin + (b * k) @ cos)
    x = scale * ((a / k) @ sin - (b / k) @ cos)
    return s, ds, x


def periodic_random_centreline(
    rng: np.random.Generator,
    base: np.ndarray,
    length: float,
    n_samples: int,
    persistence: float,
    tortuosity_target: float,
    lambda_min: float,
    min_radius: float,
    axis: int = 2,
    max_draws: int = 200,
    lambda_max: float | None = None,
) -> np.ndarray:
    """(n_samples + 1, 3) periodic random centreline about `base` (transverse), along `axis`.

    Redraws (up to max_draws) until the smallest radius of curvature is at least min_radius.
    Tortuosity is matched on a fine grid of the exact series, then the polyline is sampled."""
    zf = np.linspace(0.0, length, 4096, endpoint=False)
    for _ in range(max_draws):
        m, a, b = _slope_series(rng, length, persistence, lambda_min, lambda_max)

        def excess(c: float) -> float:
            s, _, _ = _evaluate(m, a, b, length, zf, c)
            return float(np.mean(np.sqrt(1.0 + s[0] ** 2 + s[1] ** 2))) - tortuosity_target

        hi = 1.0
        while excess(hi) < 0:
            hi *= 2.0
        c = brentq(excess, 0.0, hi, xtol=1e-12)
        s, ds, _ = _evaluate(m, a, b, length, zf, c)
        speed2 = 1.0 + s[0] ** 2 + s[1] ** 2
        kappa = np.sqrt(ds[0] ** 2 + ds[1] ** 2 + (s[0] * ds[1] - s[1] * ds[0]) ** 2) / speed2**1.5
        if 1.0 / kappa.max() < min_radius:
            continue
        z = np.linspace(0.0, length, n_samples + 1)
        _, _, x = _evaluate(m, a, b, length, z, c)
        pts = np.zeros((n_samples + 1, 3))
        ta = [i for i in range(3) if i != axis]
        pts[:, ta[0]] = base[0] + x[0]
        pts[:, ta[1]] = base[1] + x[1]
        pts[:, axis] = z
        pts[-1, ta] = pts[0, ta]       # exact closure (the series is periodic; remove round-off)
        return pts
    raise RuntimeError(f"no unfolded centreline in {max_draws} draws (tortuosity {tortuosity_target})")


def generate_random_tube_cell(
    rng: np.random.Generator,
    domain_size: float,
    axial_length: float,
    target_vf: float,
    tortuosity_target: float,
    persistence: float,
    lambda_min: float,
    n_samples: int,
    radius: float = 0.5,
    axis: int = 2,
    max_attempts_per_tube: int = 5000,
    lambda_max: float | None = None,
    overlap: str = "exact",
    point_spacing: float = 0.1,
) -> TubeCell:
    """Random sequential placement of non-overlapping random centrelines.

    overlap="exact" tests segment pairs (as the frozen generator); overlap="points" samples every
    centreline every `point_spacing` and rejects a candidate whose points come within
    2 radius + point_spacing of a placed tube's points (periodic k-d tree): conservative, since
    two sampled curves are never more than one spacing closer than their samples, at the cost of
    a gap at least point_spacing wider than contact. Used for long cells, where the exact test is slow.

    Each tube's shape is drawn once, before placement; retries move only its transverse position
    (the RSA trap of the results record 7.1). The tube count comes from the target volume fraction with
    every tube of length tortuosity_target * axial_length."""
    tube_volume = np.pi * radius**2 * tortuosity_target * axial_length
    n_tubes = round(target_vf * domain_size**2 * axial_length / tube_volume)
    ta = [i for i in range(3) if i != axis]
    seg_len = axial_length / n_samples
    band = int(np.ceil(2.0 * radius / seg_len)) + 1
    polys: list[np.ndarray] = []
    box = np.empty(3)
    box[ta] = domain_size
    box[axis] = axial_length
    placed_pts = np.empty((0, 3))
    tree = None
    for t in range(n_tubes):
        shape = periodic_random_centreline(rng, np.zeros(2), axial_length, n_samples, persistence,
                                           tortuosity_target, lambda_min, radius, axis,
                                           lambda_max=lambda_max)
        reach = float(np.abs(shape[:, ta]).max())
        dense = _resample(shape, point_spacing) if overlap == "points" else None
        for _ in range(max_attempts_per_tube):
            base = rng.uniform(0.0, domain_size, size=2)
            cand = shape.copy()
            cand[:, ta[0]] += base[0]
            cand[:, ta[1]] += base[1]
            if overlap == "points":
                pts = dense.copy()
                pts[:, ta[0]] += base[0]
                pts[:, ta[1]] += base[1]
                pts = np.mod(pts, box)
                if tree is not None:
                    d, _ = tree.query(pts, k=1, distance_upper_bound=2 * radius + point_spacing)
                    if np.isfinite(d).any():
                        continue
                polys.append(cand)
                placed_pts = np.vstack([placed_pts, pts])
                tree = cKDTree(placed_pts, boxsize=box)
                break
            clash = False
            for other in polys:
                d = np.abs(base - other[0, ta])
                d = np.minimum(d, domain_size - d)
                if np.hypot(*d) > 2 * reach + 2 * float(np.abs(other[:, ta] - other[0, ta]).max()) + 2 * radius:
                    continue
                if _fibers_overlap(other, cand, domain_size, ta, radius, band, axial_length):
                    clash = True
                    break
            if not clash:
                polys.append(cand)
                break
        else:
            raise RuntimeError(f"could not place tube {t + 1}/{n_tubes}")
    return TubeCell(polylines=tuple(polys), domain_size=domain_size, axial_length=axial_length,
                    axis=axis, radius=radius)


def _resample(poly: np.ndarray, spacing: float) -> np.ndarray:
    """Points along a polyline every `spacing` of arc length or closer (the end point excluded)."""
    seg = np.diff(poly, axis=0)
    L = np.linalg.norm(seg, axis=1)
    out = [poly[k] + np.outer(np.arange(int(np.ceil(L[k] / spacing))) / np.ceil(L[k] / spacing), seg[k])
           for k in range(len(seg))]
    return np.concatenate(out)


def _segments(cell: TubeCell) -> tuple[np.ndarray, np.ndarray]:
    ta = [i for i in range(3) if i != cell.axis]
    A, B = [], []
    for poly in cell.polylines:
        for su, sv, sa in itertools.product((-1, 0, 1), repeat=3):
            p = poly.copy()
            p[:, ta[0]] += su * cell.domain_size
            p[:, ta[1]] += sv * cell.domain_size
            p[:, cell.axis] += sa * cell.axial_length
            A.append(p[:-1])
            B.append(p[1:])
    return np.concatenate(A), np.concatenate(B)


def _nearest_segment(points: np.ndarray, A: np.ndarray, B: np.ndarray, tree: cKDTree,
                     half_len: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact distance to, and index of, the nearest segment for points within `reach`; points with
    no segment within reach get +inf. Complete: a segment within distance r has its midpoint within
    r + half_len."""
    dist = np.full(len(points), np.inf)
    idx = np.full(len(points), -1)
    AB = B - A
    L2 = np.einsum("ij,ij->i", AB, AB)
    k = 16
    todo = np.arange(len(points))
    while len(todo):
        kk = min(k, len(A))
        dmid, cand = tree.query(points[todo], k=kk)
        P = points[todo][:, None, :]
        a, ab = A[cand], AB[cand]
        t = np.clip(np.einsum("pkj,pkj->pk", P - a, ab) / L2[cand], 0.0, 1.0)
        d = np.linalg.norm(P - (a + t[..., None] * ab), axis=2)
        j = np.argmin(d, axis=1)
        best = d[np.arange(len(todo)), j]
        bound = np.minimum(best, reach) + half_len
        complete = (dmid[:, -1] > bound) | (kk == len(A))
        done = todo[complete]
        dist[done] = best[complete]
        idx[done] = cand[np.arange(len(todo)), j][complete]
        todo = todo[~complete]
        k *= 4
    dist[dist > reach] = np.inf
    return dist, idx


def voxelize_tubes(
    cell: TubeCell,
    n: int,
    n_axial: int | None = None,
    supersample: int = 4,
    inner_radius: float = 0.0,
    shell_thickness: float = 0.0,
    chunk: int = 400_000,
) -> VoxelPhases:
    """Phase fractions and voxel tangents on an n x n x n_axial grid (axial edge equal to the
    transverse one). Sub-points as voxelize_wavy_fibers; a sub-point is lumen if its distance to the
    nearest centreline segment is <= inner_radius, wall if <= radius, shell if <= radius + shell."""
    h = cell.domain_size / n
    n_ax = n if n_axial is None else n_axial
    if abs(cell.axial_length / n_ax - h) > 1e-9 * h:
        raise ValueError("voxel edge differs between axes")
    shape = [n, n, n]
    shape[cell.axis] = n_ax
    A, B = _segments(cell)
    mids = 0.5 * (A + B)
    half_len = 0.5 * float(np.linalg.norm(B - A, axis=1).max())
    tree = cKDTree(mids)
    r_out = cell.radius + shell_thickness
    coords = [(np.arange(m) + 0.5) * h for m in shape]
    centers = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1).reshape(-1, 3)
    d_mid, _ = tree.query(centers, k=1)
    band = h * np.sqrt(3.0) * 0.5
    near = np.nonzero(d_mid - half_len <= r_out + band)[0]

    offs = (np.arange(supersample) + 0.5) / supersample - 0.5
    sub = np.array(list(itertools.product(offs, offs, offs))) * h
    ns = len(sub)
    nvox = centers.shape[0]
    wall = np.zeros(nvox)
    lumen = np.zeros(nvox)
    shell = np.zeros(nvox)
    tsum = np.zeros((nvox, 3))
    tdir = (B - A) / np.linalg.norm(B - A, axis=1, keepdims=True)
    tdir = tdir * np.sign(tdir[:, cell.axis])[:, None]        # every centreline runs +axis
    step = max(1, chunk // ns)
    for start in range(0, len(near), step):
        vox = near[start:start + step]
        pts = (centers[vox][:, None, :] + sub[None, :, :]).reshape(-1, 3)
        dist, seg = _nearest_segment(pts, A, B, tree, half_len, r_out)
        dist = dist.reshape(len(vox), ns)
        seg = seg.reshape(len(vox), ns)
        is_lumen = dist <= inner_radius
        is_wall = (dist <= cell.radius) & ~is_lumen
        is_shell = (dist <= r_out) & ~is_wall & ~is_lumen
        lumen[vox] = is_lumen.sum(axis=1) / ns
        wall[vox] = is_wall.sum(axis=1) / ns
        shell[vox] = is_shell.sum(axis=1) / ns
        t = np.where(is_wall[..., None], tdir[np.where(seg < 0, 0, seg)], 0.0)
        tsum[vox] = t.sum(axis=1)
    norm = np.linalg.norm(tsum, axis=1)
    tangent = np.zeros((nvox, 3))
    tangent[:, cell.axis] = 1.0
    has = norm > 0
    tangent[has] = tsum[has] / norm[has, None]
    return VoxelPhases(wall=wall.reshape(shape), lumen=lumen.reshape(shape), shell=shell.reshape(shape),
                       tangent=np.moveaxis(tangent.reshape(*shape, 3), -1, 0), voxel_edge=h)


def stiffness_field(
    phases: VoxelPhases,
    C_matrix: np.ndarray,
    C_wall: np.ndarray,
    C_lumen: np.ndarray | None = None,
    C_shell: np.ndarray | None = None,
) -> np.ndarray:
    """(6, 6, *shape) Voigt field: the volume-weighted (Voigt) mix of the phases in each voxel,
    the wall tensor (given with its axis along z) turned onto the voxel tangent."""
    from src.uq.rve_fft_aniso import rotate_voigt, rotation_e3_to

    C_lumen = C_matrix if C_lumen is None else C_lumen
    C_shell = C_matrix if C_shell is None else C_shell
    shape = phases.wall.shape
    wall = phases.wall.reshape(-1)
    lumen = phases.lumen.reshape(-1)
    shell = phases.shell.reshape(-1)
    matrix = 1.0 - wall - lumen - shell
    field = (matrix[None, None] * C_matrix[:, :, None] + lumen[None, None] * C_lumen[:, :, None]
             + shell[None, None] * C_shell[:, :, None])
    has = np.nonzero(wall > 0)[0]
    if len(has):
        t = phases.tangent.reshape(3, -1)[:, has].T
        C_rot = rotate_voigt(np.broadcast_to(C_wall, (len(has), 6, 6)), rotation_e3_to(t))
        field[:, :, has] += wall[has][None, None] * np.moveaxis(C_rot, 0, -1)
    return field.reshape((6, 6) + shape)
