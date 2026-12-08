# Results of the ICMEM 2027 round

Section 10 of the project's results record, as printed in the paper. The figure scripts
(`src/fe_rve/generate_fig_icmem2.py`, `paper_fig_cell_atlas.py`) read their tables from this file.
Earlier sections it refers to are summarised in the paper and in `results/`.

Mesh limits: `spike_icmem2_collect.mesh_limit` applies the rule of 10.2 (all grids and the finest three, free
order when monotone). `spike_icmem2_lanec_collect.mesh_limit` fits the finest three only, plus a three-grid
Richardson value; the 10.12 build-up quotes both, and morphoGen's, as the band.

## 10. ICMEM round 2, 2026-12-02 to 05 (added 2026-12-03; families still solving are listed at the end)

For the ICMEM 2027 paper only. Sections 1 to 9 stay the record of the PEJ draft; no number in them is edited.

**One sampling rule for everything below:** `axial_images=True`, 4 sub-samples per voxel edge, Willot, tol 1e-4.
Chosen because the section 2 mesh series is monotone at 4 and has a flat step (40 to 48) at 2. All solves converged.

### 10.1 Baseline ensemble (w = 0.2, lambda/d = 4, 40 voxels a side, seeds 2026 to 2049)

| Setting | Mean E1 (GPa) | sd | Median | Mean E2 | Retention (mean of cells) | Minus section 4, paired |
|---|---|---|---|---|---|---|
| 4 sub-samples (the rule) | 15.02 | 1.00 | 14.72 | 4.46 | 0.202 | +1.25 (1.17 to 1.33) |
| 2 sub-samples | 13.86 | 0.85 | 13.61 | 4.31 | 0.186 | +0.08 (0.07 to 0.09) |

95% interval of the mean under the rule: 14.60 to 15.45 GPa. Realised Vf 0.0717.
- `axial_images` alone moves the mean by +0.08 GPa, **not the +0.17 the plan expected**. The 1 December
  value (interval 0.09 to 0.25) also carried a change of voxel edge.
- 4 against 2 sub-samples moves it by +1.17 GPa (1.09 to 1.24). A coarse-grid value depends on the sampling rule far
  more than on the end faces; the mesh limit does not (10.2).

### 10.2 Baseline mesh series (seed 2026)

| n | 24 | 32 | 40 | 48 | 64 | 80 |
|---|---|---|---|---|---|---|
| E1 (GPa) | 18.57 | 15.99 | 14.67 | 14.22 | 13.35 | 13.03 |
| E2 (GPa) | 4.83 | 4.55 | 4.36 | 4.25 | 4.13 | 4.07 |

Fit rule, written before the results were read: first- and second-order fits in h = 1/n over all grids and over the
finest three; the band is their spread; the value is the free-order fit when monotone with 0.5 <= p <= 3.

| Fit | All, order 1 | All, order 2 | Last 3, order 1 | Last 3, order 2 | Free order |
|---|---|---|---|---|---|
| E1 limit (GPa) | 10.35 | 12.55 | 11.15 | 12.32 | 12.39 (p = 1.86) |

**Limit 12.39 GPa, band 10.3 to 12.5; retention 0.166, band 0.139 to 0.168** (Vf 0.0717).
Section 2's free-order limit was 12.27 to 12.33: the limit is unchanged. The band is wider downward than 12 +- 1.5
because the stated rule includes the all-grid first-order fit.

### 10.3 Waviness sweep (seed 2026, 40 voxels)

| w | E1 (GPa) | E2 | Retention | Folded tubes |
|---|---|---|---|---|
| 0.0 | 73.77 | 4.21 | 1.000 | 0 |
| 0.1 | 36.45 | 4.36 | 0.491 | 0 |
| 0.2 | 14.67 | 4.36 | 0.197 | 0 |
| 0.3 | 8.64 | 4.45 | 0.119 | 8 |

The straight cell stays at the rule of mixtures (section 3: 73.93).

### 10.4 Folded tubes

A tube is folded when its smallest centreline radius, lambda / (4 pi^2 w), is below d/2. Largest admissible w:
0.135 at lambda/d = 2.67, 0.152 at lambda/d = 3, 0.203 at lambda/d = 4, 0.270 at lambda/d = 5.33, 0.304 at lambda/d = 6, 0.405 at lambda/d = 8, 0.608 at lambda/d = 12.
- **Admissible:** the baseline (w = 0.2 at lambda/d = 4, just inside 0.203), its mesh series and both ensembles.
- **Folded:** every cell at w = 0.25 and 0.3 at lambda/d = 4, and w = 0.2 at lambda/d = 2.67 and 3.

**Old dispersion design (section 6b), folded fraction by CoV** (geometry only, seeds 3101 to 3112): 0.28 at CoV 0, 0.49 at
0.15, 0.48 at 0.30, 0.50 at 0.45, 0.51 at 0.60. Every level of that design, its control included, holds folded tubes. The
new paired design (A4) has none.

### 10.5 Wavelength family (w = 0.2, 40 voxels unless stated)

| Cell | lambda/d | E1 (GPa) | Retention | Folded |
|---|---|---|---|---|
| nw1_s2026 (n = 40) | 12.00 | 7.36 | 0.098 | no |
| nw1_s2027 (n = 40) | 12.00 | 6.95 | 0.093 | no |
| nw2_s2026 (n = 40) | 6.00 | 9.26 | 0.124 | no |
| nw2_s2027 (n = 40) | 6.00 | 9.14 | 0.122 | no |
| nw4_s2026 (n = 40) | 3.00 | 23.88 | 0.322 | yes |
| nw4_s2027 (n = 40) | 3.00 | 23.66 | 0.319 | yes |
| cell8 (n = 27) | 2.67 | 25.77 | 0.383 | yes |
| cell16 (n = 53) | 5.33 | 10.01 | 0.140 | no |

### 10.6 Volume-fraction map (seed 2026, 36 voxels): E1 in GPa, * = folded

| Target Vf \ w | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 |
|---|---|---|---|---|---|---|---|
| 0.03 | 35.83 | 25.03 | 16.96 | 11.73 | 7.81 | 6.75* | 5.26* |
| 0.045 | 46.79 | 38.52 | 25.60 | 15.38 | 10.19 | 8.54* | 6.83* |
| 0.06 | 63.05 | 52.01 | 31.31 | 19.19 | 12.84 | 10.37* | 8.36* |
| 0.075 | 79.02 | 61.37 | 39.88 | 24.63 | 15.15 | 11.25* | 9.80* |
| 0.09 | 95.47 | 74.82 | 45.41 | 28.20 | 18.83 | 13.14* | 10.65* |
| 0.105 | 106.20 | 88.15 | 53.74 | 31.84 | 21.34 | 14.99* | 12.19* |
| 0.12 | 122.79 | 97.21 | 59.85 | 35.35 | 23.93 | 17.96* | 13.81* |

### 10.7 One-wavelength cells (B1; 12d across, one wave long, voxel about 0.31 d, random phase; none folded)

| lambda/d | w | E1, seed 2026 | E1, seed 2027 | Mean retention |
|---|---|---|---|---|
| 4 | 0.1 | 36.77 | 37.79 | 0.502 |
| 8 | 0.1 | 20.82 | 20.59 | 0.279 |
| 12 | 0.1 | 17.86 | 19.58 | 0.252 |
| 25 | 0.1 | 22.69 | 24.93 | 0.322 |
| 50 | 0.1 | 34.69 | 21.10 | 0.378 |
| 100 | 0.1 | 27.29 | not run | 0.368 |
| 4 | 0.2 | 14.67 | 14.80 | 0.198 |
| 8 | 0.2 | 8.17 | 8.12 | 0.109 |
| 12 | 0.2 | 7.41 | 6.96 | 0.096 |
| 25 | 0.2 | 8.38 | 7.17 | 0.105 |
| 50 | 0.2 | 9.18 | 9.04 | 0.122 |

Check: the lambda/d = 4, w = 0.2 slab of seed 2026 gives 14.67 GPa, as the cube of 10.3 does. At lambda/d = 25 and
w = 0.2, and at lambda/d = 50 and w = 0.1, the two arrangements differ (the latter by a factor of 1.6): with 10 to 12
tubes, two cells do not fix the trend there. One grid only (about 3.3 voxels across a tube); no mesh limit.

Against Bradshaw et al. (solid curve, corrected values; lambda/d = 100, Vf 0.10, contrast 400; ours Vf 0.07,
contrast 331, one cell at one grid): w = 0.1: theirs 0.37, ours 0.37 at lambda/d = 100. w = 0.2: theirs 0.10, ours 0.12 at
lambda/d = 50 (no cell at 100). Agreement in size, not a point-for-point match.

**AFFECTED, 8 Dec 2026: the lambda/d = 100 cell (onewave__l100_w0.1_s2026; E1 27.29, retention 0.368) has tubes that
interpenetrate.** The generator tests overlap against the nearest periodic image only; a full check (all images to +-4
cells, geometry only, no solve) finds two tubes with centrelines 0.16 d apart (contact below 1 d; nearest-image test
1.107 d). With amplitude 10 d in a 12 d cell, contacts two cells away are possible and the generator never looks there.
Do not quote the row, its retention or the Bradshaw agreement at w = 0.1 above. Every other cell of 10.7 is clear or
cannot hide a contact: amplitude below 5.5 d, or checked in full (lambda/d 50 at w = 0.2, both seeds: 1.032 and 1.045 d;
lambda/d 50 at w = 0.1, 25 and 12: min 1.007 d). Geometry check, run outside this repository.

**Full periodic-image overlap check (8 Dec; geometry only, no solve).** 29 cells checked against every image to +-4
cells: the one-wavelength cells at lambda/d 25, 50 and 100, and the 24 spread cells at CoV 0.6 (amplitudes up to 6.85 d).
One contact, the lambda/d = 100 cell above (withdrawn); **28 clear, closest pair 1.005 d** (spread cell, seed 5021).
Cells with amplitude below 5.5 d cannot touch beyond the nearest image in a 12 d cell (two cells away the centres are
at least 12 d apart along that axis, less 2a), so the generator's nearest-image test is complete for every other cell.

### 10.8 Cut-voxel mixing (B3; baseline cell, seed 2026)

| n | Voigt (the rule used) E1 | Reuss E1 | Voigt E2 | Reuss E2 |
|---|---|---|---|---|
| 40 | 14.67 | 4.79 | 4.36 | 3.58 |
| 64 | 13.35 | 6.71 | 4.13 | 3.70 |

The two rules approach each other as the grid is refined but are still a factor of two apart in E1 at n = 64.
Every E1 elsewhere is the Voigt value. Whether Reuss would reach the same limit is not shown by two grids.

### 10.9 One tube per cell, and a mean-field estimate (B2; w = 0.2, lambda/d = 4)

| Voxels across, along | E1 (GPa) | Vf | Retention |
|---|---|---|---|
| 12, 13 | 15.45 | 0.0741 | 0.201 |
| 19, 20 | 13.34 | 0.0720 | 0.178 |
| 25, 26 | 12.51 | 0.0702 | 0.171 |
| 31, 32 | 12.18 | 0.0691 | 0.169 |

At matched voxel size the single tube and the many-tube cell of seed 2026 agree: about 0.31 d, retention 0.201 against
0.197 (n = 40); about 0.2 d, 0.178 against 0.179 (n = 64). The finest single-tube value, 0.169, is close to the many-tube
mesh limit of 10.2 (0.166). One tube on a square array, one phase: not a statement about every arrangement.

Mean-field estimate (straight-tube composite of 10.3, rotated to the local slope of the sinusoid, compliance averaged
in series along the axis): retention 0.137 at w = 0.1, 0.076 at w = 0.2, 0.065 at w = 0.3. It is far below the solved values of 10.3
(0.49, 0.20, 0.12 at 40 voxels), most at small w. The estimator is written here, not taken from a paper; cite nothing for it without reading it.

### 10.10 Volume-fraction rule with independent seeds (A5; w = 0.2, 36 voxels, seeds 2026 to 2029, seven Vf)

E_t(0.2) from 28 calibration cells: **175.5 GPa**, sd 5.2, 95% prediction interval for one new cell
165 to 186 GPa. By seed: 172.4 (2026), 174.2 (2027), 180.2 (2028), 175.2 (2029).
E1 predicted from the one E_t: mean error 1.7%, largest 5.9% (in-sample). Section 9's 0.64% and 3.14%
were for one seed; arrangement scatter was not in them. E_t is a 36-voxel value, not a mesh limit.

### 10.11 Mesh series away from the baseline (A2), figure `figures/out/F12-mesh-points`

E1 in GPa by voxels a side. Same sampling and fit rule as 10.2.

| w, lambda/d | 24 | 32 | 40 | 48 | 64 | 80 |
|---|---|---|---|---|---|---|
| 0.2, 4, seed 2026 | 18.57 | 15.99 | 14.67 | 14.22 | 13.35 | 13.03 |
| 0.2, 4, seed 2027 | 19.21 | 15.97 | 14.69 | 14.16 | 13.41 | - |
| 0.2, 4, seed 2028 | 19.87 | 16.39 | 15.05 | 14.44 | 13.51 | - |
| 0.2, 4, seed 2029 | 19.53 | 16.29 | 14.95 | 14.25 | 13.36 | - |
| 0.1, 4 | 40.86 | 37.87 | 36.45 | 35.30 | 34.65 | - |
| 0.3, 4 (folded) | 11.23 | 9.61 | 8.64 | 8.26 | 7.60 | - |
| 0.2, 3 (folded) | 31.12 | 25.87 | 23.88 | 22.51 | 20.92 | - |
| 0.2, 12 | 8.65 | 7.81 | 7.36 | 7.10 | 6.78 | 6.60 |

| w, lambda/d | All, order 1 | All, order 2 | Last 3, order 1 | Last 3, order 2 | Free (p) | Limit E1 | Retention | Retention band |
|---|---|---|---|---|---|---|---|---|
| 0.2, 4, seed 2026 | 10.35 | 12.55 | 11.15 | 12.32 | 12.39 (1.86) | 12.39 | 0.166 | 0.139 to 0.168 |
| 0.2, 4, seed 2027 | 9.50 | 12.38 | 11.29 | 12.63 | 12.90 (2.45) | 12.90 | 0.173 | 0.128 to 0.173 |
| 0.2, 4, seed 2028 | 9.33 | 12.47 | 10.96 | 12.58 | 12.86 (2.29) | 12.86 | 0.173 | 0.125 to 0.173 |
| 0.2, 4, seed 2029 | 9.31 | 12.39 | 10.72 | 12.38 | 12.51 (2.08) | 12.51 | 0.168 | 0.125 to 0.168 |
| 0.1, 4 | 30.47 | 33.66 | 31.59 | 33.41 | 33.17 (1.74) | 33.17 | 0.447 | 0.411 to 0.454 |
| 0.3, 4 (folded) | 5.32 | 7.15 | 5.89 | 6.99 | 6.58 (1.53) | 6.58 | 0.090 | 0.073 to 0.098 |
| 0.2, 3 (folded) | 14.40 | 19.47 | 15.99 | 19.07 | 19.16 (1.88) | 19.16 | 0.258 | 0.194 to 0.263 |
| 0.2, 12 | 5.67 | 6.49 | 5.85 | 6.33 | 6.14 (1.40) | 6.14 | 0.082 | 0.076 to 0.087 |

Four baseline arrangements: limit 12.39 to 12.90 GPa, retention 0.166 to 0.173. Seeds 2027 to 2029 stop at n = 64,
give a free order above 2 and so have the free fit as the top of their band.

*Source:* `results/rve_icmem2_*.json` (summary in `rve_icmem2_summary.json`), `src/fe_rve/spike_icmem2_{jobs,collect}.py`.

### 10.12 the realistic cell, step by step (C1, C4), the line-ups (C2) and straightening (C3)

Added 2026-12-03 from `results/rve_icmem2_lanec.json` (`src/fe_rve/spike_icmem2_lanec{,_collect}.py`; the morphoGen runs, `_mg` and `_finite`, are not redistributed;
our solver `src/uq/rve_fft_aniso.py`, cells `src/uq/rve_realistic_geometry.py`; morphoGen 1.0.2 from its own env).
Same sampling rule as above (axial images, 4 sub-samples, Willot, tol 1e-4); all solves converged.

**Verification before use.** The anisotropic path reproduces the frozen cell (section 2: supersample 2, no axial
images) at 14.5585 (n = 24) and 13.4705 GPa (n = 40), equal to `rve_fft.py` on the same field to every digit; on the R0
cell it gives 15.99 / 14.67 / 14.22 GPa at n = 32 / 40 / 48, the values of 10.2. 24 new tests pass (rotated homogeneous
cell, anisotropic laminate closed form, isotropic path, cell geometry); `rve_fft.py` is unchanged. morphoGen gets the
same voxel field (one phase per cut-voxel mix, one grain per tangent rounded to 1 degree of its Bunge angles; the
convention was checked on one grain to 5e-5 GPa).

**Inputs** (tube diameter d = 8 nm; cell 12d, Vf 0.072 by outer diameter, PLA 3.023 GPa, nu 0.35):

| Step | Change | Values and source |
|---|---|---|
| R0 | section 10.2 cell | sinusoids w = 0.2, lambda/d = 4, solid isotropic tube 1000 GPa, nu 0.2 |
| R1 | irregular centrelines | periodic random slopes, Lorentzian spectrum, persistence lambda/2 pi, wavelengths 4, 6 and 12 d, each tube at the tortuosity of the sinusoid (1.321), no folds (min radius >= d/2); idea after Stein et al. 2015 |
| R2 | hollow tube | inner diameter 5 nm (Stein and Wardle 2016); wall 1000 GPa isotropic; lumen given the matrix modulus |
| R3 | wall soft in shear | transversely isotropic along the tangent: E_L 1000, G_LT 3.1 GPa (Stein and Wardle 2016), E_T 30 GPa (radial modulus, Palaci et al. 2005, PRL 94:175502), nu 0.2 |
| R4 | soft interphase | 1 nm shell, 0.5 E_m (assumed: no single cited value; R4s repeats it at 0.1 E_m) |
| R5 | orientation spread | two-scale average of R4 about the road axis, spread from the XRD of Patanwala et al. 2018 (FWHM 22 to 33 deg) |

**Build-up** (E1 in GPa; ratio = this step over the one before):

| Step | Ours n = 48 | morphoGen hex FFT n = 80 | Ratio, ours / morphoGen | Mesh limit (both codes) | Effective tube modulus (GPa) |
|---|---|---|---|---|---|
| R0 | 14.22 | 13.63 | | 12.39, band 10.3 to 12.5 (10.2) | about 130 |
| R1 | 8.32 | 8.01 | 0.585 / 0.588 | **7.1**, band 6.3 to 7.5 (ours n 32 to 64: 9.34 / 8.64 / 8.32 / 7.94; morphoGen 7.1; XFEM 8.77 / 8.28 / 7.94) | about 60 (49 to 65) |
| R2 | 7.17 | 7.12 | 0.863 / 0.889 | **6.3 to 6.6**, band 5.8 to 6.7 (ours n 32 to 64: 7.99 / 7.45 / 7.17 / 6.92; morphoGen 6.3) | about 50 (42 to 54) |
| R3 | 4.08 | 4.13 | 0.569 / 0.579 | **4.0**, band 3.99 to 4.08 | about 17 |
| R4 | 4.01 | 4.05 | 0.982 / 0.982 | **3.95**, band 3.90 to 4.00 | **about 16** (15 to 17) |
| R5 | | | 1.00 (nothing added) | 3.95 | about 16 |

- **The whole build-up removes about 70% of the R0 modulus** (R4/R0 = 0.28 ours at n = 48, 0.30 morphoGen at n = 80;
  0.32 on the limits). The ratios agree between the two codes within 0.03 at every step; the R3 and R4 values hardly
  move with the grid (4.13 to 4.08 from n = 32 to 48), unlike R0 to R2.
- **What each feature removes:** irregular centrelines 41%, hollow 11 to 14%, shear-soft wall 42 to 43%, interphase 2%
  (1.5% more at 0.1 E_m: R4s = 3.97 against R4 4.03 at n = 40), orientation spread 0.
- **R1 is a wavelength effect, not a shape effect.** R1w (irregular curves with every mode at lambda = 4d, same tortuosity)
  gives 13.83 GPa at n = 48 against R0 14.22 (ratio 0.97; morphoGen n = 48 0.99). The 41% of R1 comes from the 6 and 12 d
  wavelengths the random curves contain, in line with the lambda/d dependence of section 6 and 10.5.
- **R5 adds nothing.** The R4 cell's own tangents, projected as XRD with the beam normal to the layer sees them, spread
  with rms 31 deg (histogram FWHM 98 deg). Patanwala et al. measured FWHM 22 to 33 deg (Gaussian sd 9 to 14 deg). The
  cell already spreads more, so no misalignment is added; read as misalignment on top, it would move E1 by 1 to 2%
  (Voigt and Reuss within 0.01 GPa). Planar sinusoids at lambda/d = 4 match that XRD spread at **w = 0.05 to 0.08**: by
  that measurement printed tubes are far straighter than w = 0.2 (an inference from one paper's XRD, not a fit).

**Line-up (a): aligned CNT/epoxy, measured 6.4 GPa at 18% (Handlin et al. 2013; effective tube modulus 21 GPa).** Cell
12d, epoxy 3.1 GPa nu 0.37, one wave per cell (lambda/d = 12), w = 0.1, 30 tubes, Vf 0.179.

| Cell | E1 (GPa), ours n = 32 / 40 / 48 | morphoGen n = 48 / 64 / 80 | Limit, both codes | Over measured |
|---|---|---|---|---|
| H0 (R0 physics) | 63.5 / 56.1 / 51.6 | 56.5 / 49.6 / 46.4 | 27 to 42 | 4 to 7 times |
| H4 (R2 to R4 physics, sinusoids) | 18.10 / 18.41 / 18.61 | 22.05 / 21.54 / 21.22 | 19.0 to 20.8 (the codes converge from opposite sides) | **about 3 times** (effective tube modulus 92 to 102 GPa) |

H5 (R1 to R4 on a 12 x 12 x 24 d cell) is pending.

**Line-up (b): printed PLA/MWCNT.** Effective tube modulus each measurement implies if every tube lay along the load
(E_t = E_m + (E/E_0 - 1) E_m / Vf; Vf from wt% with 1.8 and 1.24 g/cm3):

| Source | Process | wt% (E/E_0) | Implied E_t (GPa) |
|---|---|---|---|
| Vidakis 2021 (strict n = 21 set) | FFF, 45 deg raster, crosshead moduli (ratios only) | 0.5 (1.05), 1 (1.34), 2.5 (1.27), 5 (1.26) | 47, 150, 50, 26 |
| Luo 2018 | printed, crosshead moduli (ratios only) | 1 (1.38), 3 (1.63), 5 (1.71), 7 (1.46) | 171, 94, 65, 32 |
| Da Silva 2025 | injection moulded, same PLA | 1 (1.005), 2 (1.04), 2.9 (1.03), 3.9 (1.07) | 5, 13, 8, 11 |
| Patanwala 2018 | FDM, roads along the load | slope dE/dVf 51.6 GPa | 55 |

Hardani 2024 (the other strict-set paper) reports no modulus. **The measured spread is 5 to 171 GPa**; the realistic cell
(R4/R5, about 16 GPa) sits inside it, near the moulded values and below the printed ones; R0 (about 130) sits at its top.
At 1 wt% the printed gains of 34 to 38% would need E_t of 150 to 171 GPa even with perfect alignment, so tube stiffness
alone cannot explain them (matrix changes, voids and crosshead compliance are not separated in those papers).

**Straightening (C3; adviser review, 26 Oct).** morphoGen, uniaxial tension along the tubes to 5% in 10 steps, n = 32,
finite strains (Hencky) against small strains on the same path:

| Cell | Small-strain tangent | Finite-strain tangent, first step to last | Change |
|---|---|---|---|
| R0 | 18.25 (constant) | 18.23 to 17.99 | -1.3% |
| R4 | 4.24 (constant) | 4.22 to 3.92 | -7.2% |

**No stiffening as the tubes straighten, up to 5% strain:** the cells soften slightly. The phases are elastic (no matrix
yield, which in PLA starts within that range), so this answers the geometric question only. The path solver integrates
the volume change per voxel (B-bar), hence 18.25 against 19.01 from morphoGen's linear solve on the same field.

**Added 3 Dec, 17:10 (the items listed as pending at 12:30).** Fit rule as 10.2 (first and second order over all grids
and the finest three; value = free order where monotone with 0.5 <= p <= 3).

- **XFEM on R0** (morphoGen, no voxel stairs; level set on the same tubes): 16.05 / 14.84 / 14.11 GPa at n = 32 / 40 / 48,
  against our 15.99 / 14.67 / 14.22. Free-order limit 11.7 (p = 1.46), band 10.2 to 12.6 (three grids only); 10.2's limit
  12.39 lies inside. *For the paper (16 words):* "Extended finite elements without voxel stairs converge to the same
  limit: 11.7 GPa, band 10.2 to 12.6."
- **XFEM on R1:** 8.77 / 8.28 / 7.94 at n = 32 / 40 / 48 (ours 9.34 / 8.64 / 8.32); band 6.3 to 7.3.
- **XFEM on H0:** 55.8 / 49.8 at n = 32 / 40 (ours 63.5 / 56.1; morphoGen FFT 73.7 / 63.0); n = 48 running.
- **R1 and R2 at n = 64:** 7.94 and 6.92 GPa; the four-grid limits are in the build-up table above (R1 7.1, R2 6.3 to 6.6).
  The step ratios at n = 64 are R1/R0 0.595 and R2/R1 0.871 (R0 at 64 from 10.2, 13.35), within 0.01 of n = 48.
- **H5** (Handlin physics as H4, random centrelines with wavelengths 12 and 24 d at the tortuosity of the w = 0.1,
  lambda/d = 12 sinusoid, 12 x 12 x 24 d): only **Vf 0.119** could be packed (20 tubes; 0.18 to 0.14 failed). Ours
  15.95 / 16.71 / 17.11 GPa (rising), morphoGen 22.06 / 21.76 / 21.59 (falling): **18 to 21 GPa**, against the measured
  4.6 to 4.8 near that Vf (Table I of Handlin, 11.0 and 17.9% interpolated): about 4 times. H5 is not softer than H4
  although it holds longer wavelengths at the same tortuosity; that is not understood and **H5 is not used for any
  claim**. *For the paper (19 words), if used at all:* "Irregular centrelines on the aligned epoxy cell left the gap to
  measurement near fourfold; that cell is not interpreted further."

**Measured-morphology line-up and calibration (solved 3 Dec 17:08 to 19:27, before the cut-off; frozen 8 Dec).** Design
and pass criteria were written in the project plan at 17:40, before the blind cells were solved.

Inputs, all cited: Handlin et al. 2013 Table I inverted to Ex = 3.07 (neat), 3.19, 3.80, 4.65, 4.59, 6.43 GPa at Vf 0, 3.9,
5.8, 9.8, 11.0, 17.9%; epoxy 3.07 GPa, nu 0.38. Waviness from Stein and Wardle 2016 Eq. 1 (measured, no 0.76 scaling): 0.107
+- 0.010 at 17.9% (0.100 used, to stay unfolded), 0.135 at 9.8%. Wavelength = the maximum wall-to-wall inter-CNT spacing
(Stein et al. 2015: 92 nm at 1%), scaled with Vf: lambda/d 1.95 (2.0 used) and 3.0. Tube 8/5 nm, E_L 1000, E_T 30 GPa, no
interphase (Handlin et al. saw none). G_LT is the one free parameter, between the cited 0.9 +- 0.3 (Stein et al. 2015, arrays)
and 3.1 GPa (Stein and Wardle 2016).

*Calibration (M18: Vf 17.9%, measured 6.43 GPa; cell Vf 0.179, 30 tubes):*

| G_LT (GPa) | n = 32 | 40 | 48 | Limit: first order / second order / free order |
|---|---|---|---|---|
| 3.1 | 8.37 | 7.91 | 7.71 | 6.34 / 7.16 / 7.46 (p = 3.17) |
| 1.0 | 6.81 | 6.51 | 6.36 | 5.43 / 5.99 / 6.00 (p = 2.03) |

The measured 6.43 lies between the two. G_LT matching it: 0.93 GPa on the n = 40 values; 1.4 to 1.5 GPa on the second- and
free-order limits; above 3.1 on the first-order limits. **Read: G_LT about 1 to 1.5 GPa, inside the cited range.** This is a
calibration of one parameter on one measurement, not a validation.

*Blind tests, at G_LT = 1.0, nothing else changed (criteria fixed beforehand):*

| Case | Measured | Model | Criterion | Result |
|---|---|---|---|---|
| M10: Handlin Vf 9.8% (cell Vf 0.095, w 0.135, lambda/d 3) | Ex 4.65 GPa | 4.36 / 4.24 / 4.16 at n 32 / 40 / 48; limit 3.77 to 4.01 (free 3.85, p = 1.2) | within 10% | **not met**: -10% at n = 48, -14 to -19% at the limit |
| P: printed PLA, Patanwala et al. 2018 (cell Vf 0.068, lambda/d 4) | slope dE/dVf 51.6 GPa | slope (E1 - E_m)/Vf: 69 at w 0.065 (n 40 and 48 agree); 98 at w 0.053, 46 at w 0.081 (n 40) | 51.6 inside the w bracket, or within 25% of P | **met by the bracket only** (P alone +35%); the bracket spans a factor two, so the test is weak |

**Not done:** the rule fixed beforehand said that if the grid correction moved the M18 fit by more than 5%, G_LT is refitted
and the blind cells rerun at it. It moved from 0.93 to about 1.45 GPa, but the rerun was not made (no new solves after the cut-off). Scaling from M18 suggests M10 would rise by about 7% at the refitted G_LT (to
about -8 to -13% of measured). That is an estimate, not a solve.

**What the line-up says:** with measured morphology and a tube shear modulus inside the cited range, the cell reaches the
measured aligned-CNT modulus at 17.9% (calibrated) and reads 10 to 17% low at 9.8% (blind). Part of the gap at 9.8% may be
the waviness reading: the Eq. 1 fit, the lambda scaling and the fold limit all enter there, and the measured Ex at 9.8 and
11.0% differ by only 0.06 GPa despite their different Vf. The printed-PLA slope is bracketed, not matched.

*Sources:* `results/rve_icmem2_lanec.json` (`lineup_measured`), from `cache/icmem2_lanec/{M18,M10,P,Pl,Ph}_g*_n*.json` (ids `<cell>_g<G_LT>_n<n>`, `src/fe_rve/spike_icmem2_lanec.py`).

**Not claimed:** a fitted interphase; a measured persistence length (the R1 spectrum is a stated choice); that R5 is
zero in printed parts in general (one XRD source); a match to printed PLA (the measured spread is too wide to test one).

### 10.13 Paired dispersion (A4; 120 solves at 40 voxels, 48 at 56; all converged)

Design (fixed 3 Dec): one wave per 12 d cell (lambda/d = 12), 10 tubes, seeds 5000 to 5023. In each
seed every tube keeps its position, direction, phase and standard-normal draw at all five CoV levels; waviness is
lognormal with mean 0.2; a draw that would fold at any level is redrawn, so **no tube folds** at any level.
Estimator: paired difference E1(CoV) - E1(0) on the same seed, each E1 first moved to Vf = 0.07 through the tube
modulus (Vf changes with arc length); raw differences beside. 95% t interval over 24 seeds, paired t test, Holm over
the four levels.

| CoV set (realised, mean over cells) | Mean E1 (GPa) | Shift, Vf-adjusted (95%) | Shift, raw (95%) | p | p, Holm |
|---|---|---|---|---|---|
| 0 | 7.29 | - | - | - | - |
| 0.15 (0.14) | 7.51 | +0.22 (0.07 to 0.38) | +0.22 (0.10 to 0.35) | 0.0058 | 0.0058 |
| 0.3 (0.28) | 8.27 | +0.96 (0.59 to 1.33) | +0.98 (0.66 to 1.30) | 1.9e-05 | 3.9e-05 |
| 0.45 (0.40) | 9.55 | +2.20 (1.54 to 2.86) | +2.26 (1.68 to 2.84) | 4.8e-07 | 1.5e-06 |
| 0.6 (0.52) | 11.21 | +3.80 (2.82 to 4.78) | +3.93 (3.05 to 4.80) | 4.1e-08 | 1.6e-07 |

Every level is above zero after Holm. The realised CoV of 10 tubes is below the set value (redrawing the folding tail
and sampling both narrow it).

**Grid check of the largest shift (CoV 0.6) at 56 voxels, same 24 seeds:** shift 3.69 GPa against 3.80 at 40; the
difference (56 minus 40) is -0.11 GPa, 95% -0.15 to -0.07, about 3% of the shift. Base E1 at 56 voxels: 6.80 GPa.

**The two cubes of Fig. 2(d) of the ICMEM copy** (seed 5000, 40 voxels): CoV 0: E1 7.31 GPa, Vf 0.0720, tube w 0.200 each,
retention 0.098. CoV 0.45: E1 11.62 GPa, Vf 0.0681, tube w mean 0.164, sd 0.073 (realised CoV 0.45), retention 0.164.

**Old design (section 6b), re-solved under the section 10 rule (seeds 3101 to 3112; wave counts drawn from 2, 3, 4;
normal draws clipped at zero): inadmissible, not a result.** 28 to 51% of its tubes fold (10.4), its CoV 0 control
is on a different design from 10.1, and A4 replaces it. Recorded only so nobody re-solves it: mean E1 15.34 at 0.0, 15.84 at 0.15, 16.47 at 0.3, 17.83 at 0.45, 19.98 at 0.6 GPa
(12 cells each). Do not quote; section 6b's shifts are retired for the ICMEM copy.

### 10.14 Pending

None. All 429 solves finished on 4 Dec 05:14 with no failure.

### 10.15 Derived values for the plots (added 2026-12-03)

The figure scripts read their plotted values from here. No new solve; arithmetic on the cells of 10.1, 10.3, 10.6, 10.7,
10.10 and 10.11, from `results/rve_icmem2_*.json`. V_f is the value realised on the grid, E_m = 3.023 GPa, E_f = 1000 GPa.

- Effective tube modulus: E_t = (E1 - (1 - V_f) E_m) / V_f
- Retention: E1 / (V_f E_f + (1 - V_f) E_m)

**Waviness sweep (cells of 10.3):**

| w | V_f | E_t (GPa) |
|---|---|---|
| 0.0 | 0.0709 | 1000.4 |
| 0.1 | 0.0714 | 471.4 |
| 0.2 | 0.0717 | 165.6 |
| 0.3 | 0.0701 | 83.1 |

**Map, E_t in GPa (cells of 10.6):**

| Target Vf \ w | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 |
|---|---|---|---|---|---|---|---|
| 0.03 | 1000.4 | 792.8 | 471.3 | 271.4 | 170.0 | 120.3 | 88.2 |
| 0.045 | 1000.4 | 798.3 | 477.3 | 274.9 | 169.6 | 119.0 | 89.8 |
| 0.06 | 1000.4 | 801.5 | 478.4 | 279.9 | 174.2 | 118.8 | 90.0 |
| 0.075 | 1000.4 | 807.6 | 479.2 | 280.4 | 172.2 | 118.2 | 89.0 |
| 0.09 | 1000.4 | 806.7 | 477.6 | 280.0 | 172.7 | 119.0 | 90.0 |
| 0.105 | 1000.4 | 805.4 | 476.3 | 280.4 | 173.4 | 119.0 | 90.2 |
| 0.12 | 1000.4 | 806.3 | 480.3 | 279.6 | 174.6 | 128.5 | 91.0 |

**Map, realised V_f:**

| Target Vf \ w | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 |
|---|---|---|---|---|---|---|---|
| 0.03 | 0.0329 | 0.0279 | 0.0298 | 0.0325 | 0.0287 | 0.0317 | 0.0263 |
| 0.045 | 0.0439 | 0.0446 | 0.0476 | 0.0454 | 0.0430 | 0.0476 | 0.0438 |
| 0.06 | 0.0602 | 0.0614 | 0.0595 | 0.0584 | 0.0573 | 0.0635 | 0.0613 |
| 0.075 | 0.0762 | 0.0725 | 0.0774 | 0.0779 | 0.0717 | 0.0714 | 0.0788 |
| 0.09 | 0.0927 | 0.0893 | 0.0893 | 0.0909 | 0.0932 | 0.0873 | 0.0876 |
| 0.105 | 0.1034 | 0.1061 | 0.1072 | 0.1039 | 0.1075 | 0.1032 | 0.1051 |
| 0.12 | 0.1201 | 0.1173 | 0.1190 | 0.1169 | 0.1219 | 0.1190 | 0.1226 |

**Baseline ensemble, E1 by seed (cells of 10.1, GPa):**

| Seed | E1 |
|---|---|
| 2026 | 14.674 |
| 2027 | 14.689 |
| 2028 | 15.048 |
| 2029 | 14.948 |
| 2030 | 18.950 |
| 2031 | 14.466 |
| 2032 | 14.398 |
| 2033 | 14.516 |
| 2034 | 14.757 |
| 2035 | 15.090 |
| 2036 | 14.507 |
| 2037 | 15.008 |
| 2038 | 15.417 |
| 2039 | 14.460 |
| 2040 | 17.199 |
| 2041 | 14.684 |
| 2042 | 14.612 |
| 2043 | 14.765 |
| 2044 | 14.907 |
| 2045 | 14.549 |
| 2046 | 14.617 |
| 2047 | 14.829 |
| 2048 | 14.539 |
| 2049 | 14.962 |

**One-wavelength cells, retention by cell (cells of 10.7):**

| lambda/d | w | Seed | Retention |
|---|---|---|---|
| 4 | 0.1 | 2026 | 0.496 |
| 4 | 0.1 | 2027 | 0.509 |
| 8 | 0.1 | 2026 | 0.280 |
| 8 | 0.1 | 2027 | 0.277 |
| 12 | 0.1 | 2026 | 0.241 |
| 12 | 0.1 | 2027 | 0.264 |
| 25 | 0.1 | 2026 | 0.307 |
| 25 | 0.1 | 2027 | 0.337 |
| 50 | 0.1 | 2026 | 0.470 |
| 50 | 0.1 | 2027 | 0.286 |
| 100 | 0.1 | 2026 | 0.368 |
| 4 | 0.2 | 2026 | 0.197 |
| 4 | 0.2 | 2027 | 0.199 |
| 8 | 0.2 | 2026 | 0.109 |
| 8 | 0.2 | 2027 | 0.109 |
| 12 | 0.2 | 2026 | 0.099 |
| 12 | 0.2 | 2027 | 0.093 |
| 25 | 0.2 | 2026 | 0.113 |
| 25 | 0.2 | 2027 | 0.096 |
| 50 | 0.2 | 2026 | 0.123 |
| 50 | 0.2 | 2027 | 0.121 |

The lambda/d = 100, w = 0.1 row of this table is **AFFECTED** (interpenetrating tubes; see the note under 10.7). Not plotted.

**Mesh series, retention by voxels a side (cells of 10.11):**

| w, lambda/d | 24 | 32 | 40 | 48 | 64 | 80 |
|---|---|---|---|---|---|---|
| 0.1, 4 | 0.551 | 0.511 | 0.491 | 0.476 | 0.467 | - |
| 0.2, 4, seed 2026 | 0.250 | 0.215 | 0.197 | 0.191 | 0.179 | 0.175 |
| 0.2, 4, seed 2027 | 0.258 | 0.215 | 0.197 | 0.190 | 0.180 | - |
| 0.2, 4, seed 2028 | 0.268 | 0.220 | 0.202 | 0.194 | 0.181 | - |
| 0.2, 4, seed 2029 | 0.262 | 0.219 | 0.201 | 0.191 | 0.179 | - |
| 0.2, 3 (folded) | 0.420 | 0.349 | 0.322 | 0.304 | 0.282 | - |
| 0.3, 4 (folded) | 0.154 | 0.132 | 0.119 | 0.113 | 0.104 | - |
| 0.2, 12 | 0.116 | 0.104 | 0.098 | 0.095 | 0.091 | 0.088 |

### 10.16 Tubes per cell (added 2026-12-03, from the result files; no new solve)

| Family | Tubes per cell |
|---|---|
| Ensembles (10.1), baseline mesh series (10.2), mixing (10.8), three more baseline arrangements (10.11) | 10 |
| Waviness sweep (10.3) | 13 at w = 0, 12 at w = 0.1, 10 at w = 0.2, 8 at w = 0.3 |
| Mesh series (10.11): w 0.1; w 0.3; lambda/d 3; lambda/d 12 | 12; 8; 10; 10 |
| Wavelength family (10.5): 12 d cells; 8 d cell; 16 d cell | 10; 4; 17 |
| One-wavelength cells (10.7): w 0.1; w 0.2 | 12; 10 |
| One tube per cell (10.9) | 1 |
| Volume-fraction seeds (10.10), seeds 2027 to 2029, target Vf 0.03 to 0.12 | 4, 6, 8, 10, 13, 15, 17 |
| Paired dispersion (A4) | 10 |

**Map (10.6), tubes by target Vf and w:**

| Target Vf \ w | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 |
|---|---|---|---|---|---|---|---|
| 0.03 | 6 | 5 | 5 | 5 | 4 | 4 | 3 |
| 0.045 | 8 | 8 | 8 | 7 | 6 | 6 | 5 |
| 0.06 | 11 | 11 | 10 | 9 | 8 | 8 | 7 |
| 0.075 | 14 | 13 | 13 | 12 | 10 | 9 | 9 |
| 0.09 | 17 | 16 | 15 | 14 | 13 | 11 | 10 |
| 0.105 | 19 | 19 | 18 | 16 | 15 | 13 | 12 |
| 0.12 | 22 | 21 | 20 | 18 | 17 | 15 | 14 |

### 10.17 Straight tubes against the three closed forms (added 2026-12-03; plot values, no new solve)

The four fractions of section 1 as plotted in the paper's Fig. 2(a) and (b). R^2 = 1 - SS_res / SS_tot, each closed form
predicting the four FFT points. Four points on a nearly straight line: R^2 says little that the deviations do not.

| V_f | FFT-RVE E1 (GPa) | Rule of mixtures (GPa) | Mori-Tanaka (GPa) | Halpin-Tsai (GPa) |
|---|---|---|---|---|
| 0.0200 | 22.969 | 22.963 | 22.963 | 22.645 |
| 0.0494 | 52.263 | 52.249 | 52.250 | 51.489 |
| 0.0800 | 82.807 | 82.781 | 82.783 | 81.589 |
| 0.1250 | 127.684 | 127.645 | 127.647 | 125.873 |

| Model | R^2 | Largest deviation |
|---|---|---|
| Rule of mixtures | 1.0000 | 0.031% |
| Mori-Tanaka | 1.0000 | 0.029% |
| Halpin-Tsai | 0.9991 | 1.481% |

*Source:* `results/rve_fft_rigor.json`.
