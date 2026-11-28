"""Wavy continuous through-fiber geometry for Tier-3 FE-RVE homogenization.

Extends the straight aligned-fiber model (rve_continuous_geometry.py) with
sinusoidal waviness: each fiber still threads the full RVE along a fixed axis and
wraps periodically, but its centerline is displaced transversely by a sinusoid
of amplitude a and wavelength lambda. The dimensionless waviness ratio

    w = a / lambda

is the standard sinusoidal-fiber waviness parameter (Berhan, Yi & Sastry 2004,
J. Appl. Phys. 95(9):5027; Shao et al. 2009, Compos. Struct. 87(3):274). Holding
w = 0 recovers a straight fiber. The centerline is sampled as a piecewise-linear
polyline -- the same piecewise-segment construction Doh et al. (2020, Carbon 172)
use for explicit wavy CNTs -- so the segment-distance primitives already in
rve_geometry.py can be reused for overlap and voxel tagging.

Periodicity: choosing lambda = domain_size / n_waves (integer n_waves) makes the
transverse displacement close on itself across the axial boundary, so a wavy
fiber is genuinely periodic in all three directions.

Volume accounting: a wavy fiber of contour length L_c > L (axial length) sweeps a
tube of volume ~ pi r^2 L_c (thin-tube approximation; exact only when the
curvature radius stays well above r, which bounds the usable waviness range at
fixed wavelength). To isolate tortuosity from filler volume in a
waviness-knockdown study, the fiber count is set from the contour length so the
volume fraction is held fixed as w varies -- hence contour_length is a
first-class quantity here. The classifier's tagged element fraction is the
ground-truth volume fraction used by the solve; this estimate only sets targets.

This module (representation, sampler, contour length) is step 1a; placement and
tagging follow in later steps.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from src.uq.rve_geometry import closest_points_segment_segment


@dataclass(frozen=True)
class WavyFiber:
    """One wavy continuous fiber: a sinusoidal centerline along `axis`.

    `base_center` is the transverse-plane position the sinusoid oscillates about;
    `wave_dir` is the (unit) transverse direction of oscillation; `phase` offsets
    the sinusoid. All lengths are in units of fiber diameter d (radius = 0.5).
    """

    base_center: np.ndarray  # (2,) transverse-plane coordinates
    wave_dir: np.ndarray     # (2,) unit vector in the transverse plane
    phase: float
    amplitude: float         # a, in diameters
    wavelength: float        # lambda, in diameters
    axis: int = 2
    radius: float = 0.5


def wavelength_for_n_waves(domain_size: float, n_waves: int) -> float:
    """Wavelength that fits `n_waves` full periods in the domain (axial periodicity)."""
    if n_waves < 1:
        raise ValueError("n_waves must be a positive integer.")
    return domain_size / n_waves


def amplitude_for_ratio(waviness_ratio: float, wavelength: float) -> float:
    """Sinusoid amplitude a = w * lambda from the waviness ratio w."""
    if waviness_ratio < 0.0:
        raise ValueError("waviness_ratio must be non-negative.")
    return waviness_ratio * wavelength


def _transverse_axes(axis: int) -> list[int]:
    return [a for a in range(3) if a != axis]


def fiber_polyline(fiber: WavyFiber, domain_size: float, n_samples: int) -> np.ndarray:
    """Sample the fiber centerline as an (n_samples + 1, 3) polyline over [0, domain_size].

    The axial coordinate runs uniformly from 0 to domain_size along `fiber.axis`;
    the two transverse coordinates follow base_center + a*sin(2*pi*z/lambda + phase)
    along `fiber.wave_dir`.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")
    z = np.linspace(0.0, domain_size, n_samples + 1)
    offset = fiber.amplitude * np.sin(2.0 * np.pi * z / fiber.wavelength + fiber.phase)
    transverse = fiber.base_center[None, :] + offset[:, None] * fiber.wave_dir[None, :]

    pts = np.zeros((n_samples + 1, 3))
    ta = _transverse_axes(fiber.axis)
    pts[:, ta[0]] = transverse[:, 0]
    pts[:, ta[1]] = transverse[:, 1]
    pts[:, fiber.axis] = z
    return pts


def contour_length(fiber: WavyFiber, domain_size: float, n_samples: int) -> float:
    """Arc length of the sampled centerline polyline (>= domain_size; grows with w)."""
    pts = fiber_polyline(fiber, domain_size, n_samples)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


@dataclass(frozen=True)
class WavyFiberGeometry:
    """A generated periodic RVE of wavy continuous through-fibers.

    `fibers` carry the sinusoid parameters; re-sample with `fiber_polyline` at
    `n_samples` to recover the polylines used for placement and tagging.
    `achieved_vf` is the thin-tube geometry estimate (n_fibers * pi r^2 L_c /
    V); the classifier's tagged element fraction is the ground-truth volume
    fraction used by the solve.
    """

    domain_size: float
    fibers: tuple[WavyFiber, ...]
    axis: int
    radius: float
    waviness_ratio: float
    n_waves: int
    n_samples: int
    target_vf: float
    achieved_vf: float
    axial_size: float | None = None  # slab cells only; None means a cube of side domain_size

    @property
    def axial_length(self) -> float:
        """Cell length along the fibre axis (domain_size for a cube)."""
        return self.domain_size if self.axial_size is None else self.axial_size

    def require_cube(self) -> None:
        """Raise for slab cells: code written for cubes must not treat a slab as one."""
        if self.axial_size is not None:
            raise ValueError("this code assumes a cubic cell; the geometry is a slab (axial_size is set)")


def _fibers_overlap(
    pts_p: np.ndarray,
    pts_q: np.ndarray,
    domain_size: float,
    transverse_axes: list[int],
    radius: float,
    band: int,
    axial_length: float | None = None,
) -> bool:
    """True if two sampled fiber tubes come within 2*radius anywhere (periodic).

    Compares segments under the 9 transverse periodic images of `pts_q`. Because
    both polylines are sampled at identical axial stations, only segment pairs
    whose axial indices are within `band` can be close enough to touch (segments
    farther apart in the axial index are separated in z by more than 2*radius);
    the axial periodic wrap needs no separate image because a wavy fiber is
    axially periodic, so the boundary configuration is already present in the
    interior. Early-exits on the first contact.
    """
    min_gap = 2.0 * radius
    n_seg = len(pts_p) - 1
    for su, sv in itertools.product((-1, 0, 1), repeat=2):
        q = pts_q.copy()
        q[:, transverse_axes[0]] += su * domain_size
        q[:, transverse_axes[1]] += sv * domain_size
        for k in range(n_seg):
            p1, p2 = pts_p[k], pts_p[k + 1]
            m_lo = max(0, k - band)
            m_hi = min(n_seg, k + band + 1)
            for m in range(m_lo, m_hi):
                if closest_points_segment_segment(p1, p2, q[m], q[m + 1]) < min_gap:
                    return True
    if axial_length is None:
        return False
    # One wave per cell: the axial seam is not repeated inside the cell, so test it.
    # A copy shifted up meets the top of p with the bottom of q, a copy shifted down the reverse.
    axis = next(a for a in range(3) if a not in transverse_axes)
    reach = min(n_seg, band + 1)
    for su, sv in itertools.product((-1, 0, 1), repeat=2):
        for shift, p_range, q_range in (
            (+1, range(n_seg - reach, n_seg), range(0, reach)),
            (-1, range(0, reach), range(n_seg - reach, n_seg)),
        ):
            q = pts_q.copy()
            q[:, transverse_axes[0]] += su * domain_size
            q[:, transverse_axes[1]] += sv * domain_size
            q[:, axis] += shift * axial_length
            for k in p_range:
                for m in q_range:
                    if closest_points_segment_segment(pts_p[k], pts_p[k + 1], q[m], q[m + 1]) < min_gap:
                        return True
    return False


def generate_wavy_fiber_geometry(
    target_vf: float,
    domain_size: float,
    rng: np.random.Generator,
    waviness_ratio: float,
    n_waves: int,
    radius: float = 0.5,
    axis: int = 2,
    n_samples: int = 48,
    max_attempts_per_fiber: int = 5000,
    waviness_cov: float = 0.0,
    n_waves_choices: tuple[int, ...] | None = None,
    axial_size: float | None = None,
) -> WavyFiberGeometry:
    """Place non-overlapping wavy continuous fibers, holding volume fraction ~fixed as w varies.

    The fiber count is set from the contour length so that the (thin-tube)
    volume fraction stays near `target_vf` regardless of waviness ratio -- this
    is what lets a waviness-knockdown study vary tortuosity at fixed filler
    volume. Placement is periodic 2D base-RSA with a broad-phase base-distance
    prune and a segment-level narrow-phase overlap test (`_fibers_overlap`).
    Raises RuntimeError if a fiber cannot be placed within the attempt budget.

    By default every fiber shares the nominal `waviness_ratio` and `n_waves`
    (this is the geometry every existing result was solved on -- unchanged,
    and no extra RNG draws are made on this path so seeded runs are bit-for-bit
    reproducible). Two optional knobs disperse waviness per fiber for a
    sensitivity study:

    `waviness_cov` draws each fiber's waviness ratio from a normal distribution
    centered on `waviness_ratio` with that coefficient of variation, clamped to
    be non-negative. `n_waves_choices`, if given, draws each fiber's `n_waves`
    uniformly from the tuple instead of using the fixed `n_waves` argument --
    wavelength is then `domain_size / n_waves` for that fiber, which keeps
    every fiber exactly axially periodic (integer waves per fiber is a hard
    requirement; never draw a continuous wavelength).

    `axial_size` makes the cell a slab of side `domain_size` and length `axial_size`
    along the fibre axis (wavelength is then axial_size / n_waves). It is how the
    RVE-size study varies the cross-section without lengthening the cell: every fibre
    repeats each wavelength, so a cell longer than one wavelength adds no information.
    With the default None the cell is a cube and every draw is unchanged. When the slab
    is a single wave the axial seam is tested too, because it is not inside the cell.
    """
    if target_vf < 0.0:
        raise ValueError("target_vf must be non-negative.")
    if domain_size <= 0.0:
        raise ValueError("domain_size must be positive.")
    if radius <= 0.0:
        raise ValueError("radius must be positive.")
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1, or 2; got {axis}.")
    if waviness_ratio < 0.0:
        raise ValueError("waviness_ratio must be non-negative.")
    if waviness_cov < 0.0:
        raise ValueError("waviness_cov must be non-negative.")
    if n_waves_choices is not None:
        if len(n_waves_choices) == 0:
            raise ValueError("n_waves_choices must be non-empty if provided.")
        if any(nw < 1 for nw in n_waves_choices):
            raise ValueError("n_waves_choices must contain only positive integers.")

    length = domain_size if axial_size is None else axial_size
    if length <= 0.0:
        raise ValueError("axial_size must be positive.")
    wavelength = wavelength_for_n_waves(length, n_waves)
    amplitude = amplitude_for_ratio(waviness_ratio, wavelength)
    transverse_axes = _transverse_axes(axis)
    seam = None if (axial_size is None or n_waves > 1) else length

    reference = WavyFiber(
        base_center=np.zeros(2), wave_dir=np.array([1.0, 0.0]), phase=0.0,
        amplitude=amplitude, wavelength=wavelength, axis=axis, radius=radius,
    )
    l_c = contour_length(reference, length, n_samples)
    fiber_volume = np.pi * radius**2 * l_c
    domain_volume = domain_size**2 * length
    n_target = round(target_vf * domain_volume / fiber_volume)

    seg_len = length / n_samples
    band = int(np.ceil(2.0 * radius / seg_len)) + 1
    dispersed = waviness_cov > 0.0 or n_waves_choices is not None

    fibers: list[WavyFiber] = []
    polylines: list[np.ndarray] = []
    for _ in range(n_target):
        # Draw this fiber's waviness ONCE, before any placement attempt. Drawing it
        # inside the attempt loop biases the accepted population toward low
        # amplitude: a fatter fiber sweeps more volume, fails the overlap test more
        # often, and gets resampled away, so the realized mean waviness lands below
        # nominal (measured at -3.1% for cov=0.30). Only position, phase, and
        # oscillation direction are resampled on retry.
        if n_waves_choices is not None:
            fiber_wavelength = wavelength_for_n_waves(length, int(rng.choice(n_waves_choices)))
        else:
            fiber_wavelength = wavelength
        if waviness_cov > 0.0:
            fiber_w = max(float(rng.normal(waviness_ratio, waviness_cov * waviness_ratio)), 0.0)
        else:
            fiber_w = waviness_ratio
        fiber_amplitude = amplitude_for_ratio(fiber_w, fiber_wavelength)

        placed = False
        for _attempt in range(max_attempts_per_fiber):
            base = rng.uniform(0.0, domain_size, size=2)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            wave_dir = np.array([np.cos(angle), np.sin(angle)])
            phase = rng.uniform(0.0, 2.0 * np.pi)

            candidate = WavyFiber(
                base_center=base, wave_dir=wave_dir, phase=phase,
                amplitude=fiber_amplitude, wavelength=fiber_wavelength, axis=axis, radius=radius,
            )
            candidate_poly = fiber_polyline(candidate, length, n_samples)

            ok = True
            for other, other_poly in zip(fibers, polylines):
                delta = np.abs(base - other.base_center)
                delta = np.minimum(delta, domain_size - delta)
                pair_reach = other.amplitude + fiber_amplitude + 2.0 * radius
                if np.hypot(delta[0], delta[1]) > pair_reach:
                    continue  # footprints too far apart to touch
                if _fibers_overlap(other_poly, candidate_poly, domain_size, transverse_axes, radius, band, seam):
                    ok = False
                    break
            if ok:
                fibers.append(candidate)
                polylines.append(candidate_poly)
                placed = True
                break
        if not placed:
            raise RuntimeError(
                f"Could not place wavy fiber {len(fibers) + 1}/{n_target} after "
                f"{max_attempts_per_fiber} attempts (target_vf={target_vf}, "
                f"domain_size={domain_size}, waviness_ratio={waviness_ratio}). "
                "Packing is likely infeasible -- try a larger domain or a lower target_vf."
            )

    if dispersed:
        achieved_vf = sum(
            np.pi * radius**2 * contour_length(f, length, n_samples) for f in fibers
        ) / domain_volume
    else:
        achieved_vf = len(fibers) * fiber_volume / domain_volume
    return WavyFiberGeometry(
        domain_size=domain_size,
        fibers=tuple(fibers),
        axis=axis,
        radius=radius,
        waviness_ratio=waviness_ratio,
        n_waves=n_waves,
        n_samples=n_samples,
        target_vf=target_vf,
        achieved_vf=achieved_vf,
        axial_size=axial_size,
    )
