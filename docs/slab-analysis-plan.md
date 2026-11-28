# Slab study: analysis fixed before the runs (26 Nov)

**What was found when the slab code was reviewed (independent review, then reproduced here).**
- The cube voxelizer does not tile the fibres across the axial seam (`axial_images` is new and off by default, so
  every cube number is reproduced bit for bit). Measured on the same fibres and mesh: 8d seed 3000, E1 12.236
  to 12.476 GPa (+1.97%, reproduced here), Vf +0.4%; the review also found 12d seed 2026 C33 +0.69% and 16d
  seed 3000 C33 +0.34%, so the bias falls about as 1/L. `slab-check` measures the 12d offset on the frozen seed.
- A one-wave slab needs the seam handled in fibre placement too (new, tested): the cube never needed it because
  its own interior repeats the fibres. The same omission exists for the old one-wave cubes of the wavelength
  sweep and for dispersed `n_waves_choices` of 2, 3 and 4 (tubes can overlap across the seam; the docstring of
  `_fibers_overlap` is too strong there). Not rerun; recorded.
- The first slab plan (widths 40, 52, 78, 104 voxels) left Vf spread over 0.0018 (about 0.26 GPa, the size of
  the effect). **Changed to widths 39, 53, 78, 103 voxels (12.0, 16.3, 24.0, 31.7 d; 10, 18, 39, 68 fibres; voxel
  Vf 0.0715, 0.0699, 0.0700, 0.0699).** Width 39 is the frozen 12d cross-section: seeds 2026 to 2049 reproduce
  the 24 frozen fibre sets (checked 24 of 24), which gives a paired bridge to the old cubes. Seeds are disjoint
  per width (2026 to 2055, 6000, 7000, 8000 blocks); counts 30, 20, 16, 12. Old cubes and slabs are two
  separate series (voxel edge 0.3 against 0.3077 and the seam), linked only by the paired width-39 seeds.
- The extra 8d and 16d cube seeds were dropped: cubes carry both confounds.

**Analysis (fixed now; any change after the data are in is labelled as post hoc).**
1. Data: slab series only, with no trimming or outlier rule. Old cubes are reported separately as superseded.
2. Estimand: the mean single-cell E1 μ(N) and its sd σ(N) against the fibre count N, at Vf 0.07. Size is the
   transverse area (N), not the volume.
3. Vf: widths 53, 78, 103 are within 7e-5 of 0.07 and unadjusted; width 39 is adjusted with dE1/dVf = 147 GPa
   (± 20%, propagated into its interval).
4. Reference μ∞: the pooled mean of widths 78 and 103 if they differ by under 2 standard errors; otherwise a
   weighted fit μ(N) = μ∞ + b/N, reporting b with its interval and claiming nothing about an edge.
5. Decision for "12d is adequate for the ensemble mean": Δ = μ(39, adjusted) minus μ∞, margin ± 0.5 GPa (a third
   of the ± 1.5 GPa discretisation band). Adequate if the 90% bootstrap interval of Δ lies inside ± 0.5; not
   adequate if the 95% interval excludes 0 and |Δ| exceeds 0.5; otherwise inconclusive. Expected SE(Δ) is about
   0.17, so adequacy can be shown only if |Δ| is below about 0.22; state that power.
6. Scatter: regress log σ on log N with a bootstrap interval; the two-dimensional random-field prediction is
   slope −0.5. Report σ√N per width. Claim only "consistent or inconsistent with N^-1/2"; no integral range from
   four points. Report the number of 12d cells needed for ± 2% at 95% on the mean. A single 12d cell (sd 0.86,
   about ± 13%) is never an RVE.
7. Tail: ρ = [E_s(fine)/Ē_b(fine) − 1] / [E_s(coarse)/Ē_b(coarse) − 1], with Ē_b the mean of the bulk seeds at the
   same mesh. ρ at or above 0.85: the excess persists, consistent with a real arrangement. ρ at or below 0.75:
   artefact dominated. Between: inconclusive. Report each seed's minimum tube gap alongside. Two meshes can
   only weakly separate the two; a sharper test (Reuss mixing in partial voxels, or pushing the closest pair
   apart) needs code and is not run.
8. What would overturn "12d is adequate": the 95% interval of Δ wholly below −0.5 or above +0.5 GPa, or μ still
   drifting between widths 78 and 103 by more than 2 standard errors.
9. Paired bridge: E1(width-39 slab) minus E1(frozen cube) over seeds 2026 to 2049, mean and interval; this is the
   seam plus voxel-edge offset and corrects the frozen ensemble mean. It goes into RESULTS-FROZEN as a known
   bias, not as a new headline.

**Runs (about 8 to 10 h, one heavy job at a time):** `slab-check` (must pass: identical voxel fields, E1 equal to
1e-8), then `slab`, then `tail`, all through `src/fe_rve/spike_kanit_followup.py`, under `caffeinate`.

