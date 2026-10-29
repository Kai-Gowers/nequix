# Model-side interlayer landscape (registry x gap)

`scripts/model_registry_landscape.py` on the configurations of `workflow/scripts/registry_gap_scan.py` (4x4 registry grid x
dz {-0.3, 0, +0.3} A + breathing curve, 53 per bilayer; same tags as the DFT run dirs). `v5_all/` = v5 cellrelax baresub-e20
(bare, `ft_*`), the D3 term (`d3_*`), their sum = the deployed model (`ftd3_*`), omat-1 zero-shot (`base_*`); job 3227925,
2026-10-26. `results.csv` one row per configuration, `summary.csv` one per bilayer.

## First reading (2026-10-26, before any DFT scan data)

Cross-checked against `phonon_comparisons/v5_tmd_cellrelax_gamma_interlayer_d3/` (Γ shear / breathing of the same model on the
48 references, overlap-identified, job 3227926): the equilibrium shear curvature `ftd3_Kshear_eq` reproduces K = μ(2πν)² from the
Γ shear frequency to ≈1 % in every bilayer, so the two tools agree.

* **The model's shear stiffness is nearly the same for every bilayer.** K_shear(ft+D3) spans 0.11–0.19 eV/Å² across the 42
  bilayers while the DFT references span 0.05–0.68 (corr 0.36). Γ shear: model 0.43–0.69 THz for DFT 0.34–1.07; mean error
  −0.17 THz, RMS 0.24 (base −0.20 / 0.27). The fine-tune moved K_shear only slightly from omat-1 and left the stacking-fault
  corrugation untouched (ft+D3 vs base within a few meV in all 42) — expected, since no training label depends on registry.
* Breathing is where the fine-tune helped: mean error +0.06 THz, RMS 0.15 (base +0.26 / 0.31); the model's breathing-curve
  minimum sits within +0.00…+0.04 Å of the DFT gap at the symmetric registry (`ftd3_dz_min_A`).
* So the twisted-cell defect (imaginary / too-stiff phason) is the untwisted-cell defect seen through a moiré: one generic
  sliding stiffness instead of a material- and stacking-dependent one. The registry scan labels exactly that quantity.
* Caveat: the DFT shear values are the hiphive / raw production-INCAR references (±0.3 THz on the Γ pair for some cells),
  but the model's compressed range is far outside that uncertainty.

## DFT pilot scan vs the model (2026-10-28, `dft_pilot4/`)

`workflow/scripts/registry_gap_scan_analyze.py --pilot --model-csv v5_all/results.csv --gamma-csv
../v5_tmd_cellrelax_gamma_interlayer_d3/results.csv` on the finished pilot (jobs 3227689–92, 212/212 statics, all SCF-converged
≤ 36 iterations). `dft_configs.csv` = one row per configuration (bare-PBE E, F_top, σ), `dft_summary.csv` = one per bilayer.

Landscape sanity: in-plane force on the top layer at (0,0,0) is 0 to 1e-4 eV/Å; the dz=0 GSFE has its minimum at the
symmetric registry in all 4, is C3-symmetric to 0.00 meV, and a two-shell Fourier fit (13 terms, fit jointly to the 16
energies and 32 force components) reproduces it to 0.1–0.7 meV / 2–4 meV/Å. Bare PBE has no breathing minimum (monotonic
to dz = +1 Å, −62…−72 meV); with the analytic D3 term added the minimum sits at dz = +0.01…+0.03 Å of the PBE+D3 gap. The
(0,0,0) labels agree with the v5 bare-subtract training rows to 0.4 meV/atom, 0.01 GPa, 3 meV/Å (grid-tight vs production
INCAR), so the two label sources can be mixed.

> **Superseded 2026-10-29 (see the next section):** every "K_shear DFT fit" and "Γ shear: scan" number below is 2× / √2× too
> large (factor-2 bug in `gsfe_fit`'s Hessian, `dft_summary.csv` has since been regenerated with the fix). The corrected scan
> curvature agrees with the 1×1 grid-tight Γ probe, and it is the *references* that are off. Kept for the record.

| bilayer | corrugation (meV/cell) | K_shear DFT fit + D3 (eV/Å²) | K from reference Γ shear | model ft+D3 | omat-1 | Γ shear: scan / reference / model (THz) | ft E_rel RMS (meV) |
|---|---|---|---|---|---|---|---|
| MoS2_bilayer_3R | 214 | 0.360 | 0.374 | 0.157 | 0.101 | 1.048 / 1.069 / 0.693 | 64 (grid 34) |
| WS2_bilayer_2H | 180 | 0.366 | 0.376 | 0.138 | 0.073 | 0.850 / 0.861 / 0.522 | 53 (28) |
| MoS2_MoTe2_2H | 259 | 0.507 | 0.216 | 0.146 | 0.162 | **1.062 / 0.693** / 0.569 | 80 (55) |
| MoTe2_WSe2_2H | 263 | 0.502 | 0.362 | 0.161 | 0.174 | **0.841 / 0.715** / 0.477 | 69 (49) |

* The model's registry landscape is 25–35 % too shallow everywhere (ft − DFT at the saddle/maximum registries −30…−90
  meV, always negative) and its K_shear is 2.3–3.5× too small; omat-1 is similar. This is what the scan rows train.
* **Homobilayers: the rigid-shift curvature reproduces the reference Γ shear to 1–2 %** (so intralayer relaxation in the
  shear mode is negligible, as the model's own Hessian-block vs Γ comparison already showed). **Heterobilayers do not:**
  the grid-tight landscape implies Γ shear 1.06 / 0.84 THz where the 4×4×1 production-INCAR references (0.01 Å
  displacements, interlayer forces ~1–2 meV/Å, i.e. at the egg-box noise level that broke the twisted Γ pair) give 0.69
  (hiphive-refit; plain phonopy 0.57) / 0.72. Suspect: the reference interlayer FCs. Decisive check submitted the same day:
  `workflow/scripts/registry_gap_scan_gamma_probe.py` (1×1 cell, grid-tight + IVDW=12, amplitudes 0.01 / 0.03 Å; Γ is
  exact from a 1×1 cell), jobs 3235340–43 → `--collect`.
* Breathing: Kzz from the DFT+D3 curve (3-point parabola at ±0.15 Å) 0.50–0.66 vs reference Γ-breathing 0.52–0.78,
  model 0.58–0.69 — within the parabola's anharmonic error, not diagnostic.

## Γ probe, fit correction and the v6 pilot (2026-10-29)

**Factor-2 bug.** `gsfe_fit` in `workflow/scripts/registry_gap_scan_analyze.py` fits one real cos/sin pair per ±G star member,
so its Hessian needs no "factor 2 for the ±G pair"; the old code returned exactly 2.000× the curvature of its own `energy()`
(verified by finite difference). Fixed and `dft_pilot4/` regenerated (configs unchanged; only the `Kshear_*`, `Kshear_dft_plus_d3`
and `gamma_shear_from_scan_THz` columns move). The same fit applied to the *model's* landscape, where the direct Hessian K is known,
gives 0.29–0.31 (buggy) → 0.145–0.15 (fixed) vs direct 0.156 for MoS2_bilayer_3R, i.e. the fit itself is fine to ~7 %.

**Γ probe (jobs 3235340–43, `workflow/scripts/registry_gap_scan_gamma_probe.py --pilot --collect`).** 1×1 cell, grid-tight
INCAR + IVDW=12, 21×21×1 k, amplitudes 0.01 and 0.03 Å (results identical to 0.003 THz; undisplaced-cell forces ≤ 8 meV/Å,
subtracting them changes nothing; symmetrisation changes nothing). Rigid-layer K (sum of the interlayer FC block) equals
μ(2πν)² of the eigenmode to 2 % in every FC set below, so intralayer relaxation is negligible and K_shear ↔ Γ shear is a clean
one-to-one map.

| bilayer | Γ shear: reference / **probe** / scan fit+D3 corrected (THz) | Γ breathing: reference / **probe** (THz) | K_shear: reference / **probe** / scan (eV/Å²) | model K ft+D3: v5 / **v6** |
|---|---|---|---|---|
| MoS2_bilayer_3R | 1.069 / **0.766** / 0.743 | 1.312 / **1.206** | 0.380 / **0.196** / 0.181 | 0.157 / **0.199** |
| WS2_bilayer_2H | 0.861 / **0.601** / 0.601 | 1.008 / **1.046** | 0.380 / **0.186** / 0.183 | 0.138 / **0.164** |
| MoS2_MoTe2_2H | 0.693 (plain phonopy 0.566) / **0.741** / 0.751 | 1.084 / **1.189** | 0.218 (plain 0.150) / **0.252** / 0.253 | 0.146 / **0.173** |
| MoTe2_WSe2_2H | 0.715 / **0.586** / 0.595 | 1.047 / **0.930** | 0.371 / **0.248** / 0.250 | 0.161 / **0.176** |

* Two independent grid-tight calculations (finite displacements in the 1×1 cell; rigid-shift energies + forces on the 4×4 grid)
  agree to ≤ 0.02 THz. The production-INCAR references (`FINAL_RESULTS_HEALTHY`, 5×5×1 / 4×4×1, 0.01 Å, LREAL=Auto, EDIFF 1E-6)
  are off by **+0.30 / +0.26 / −0.05 / +0.13 THz in Γ shear** (their interlayer K is 0.37–0.38 eV/Å² in three bilayers of very
  different chemistry — the same spurious value — vs 0.19–0.25) and by +0.11 / −0.04 / −0.11 / +0.12 THz in breathing. The
  unsymmetrised reference FCs already hold the inflated interlayer block, so it is not an ASR artefact of phonopy's
  symmetrisation. For MoS2 the probe (25.5 / 40.2 cm⁻¹) is also where experiment puts bilayer MoS2 (≈ 23 / 40 cm⁻¹); the
  reference's 35.7 cm⁻¹ shear is not. Attribution (production INCAR vs k-mesh/supercell) is running as two 1×1 controls,
  `gamma_probe/a0.010_prod/` (production INCAR verbatim, 21×21×1) and `a0.010_k35/` (grid-tight, 35×35×1), jobs 3244189–90.
* Consequence: the 48 reference Hessians the model is fine-tuned on carry a 0.1–0.3 THz interlayer-mode error, and every
  `*_gamma_interlayer_*` eval measures against those labels. The model never reached the inflated reference values
  (v5 Γ shear 0.69 / 0.52 / 0.57 / 0.47 THz, "0.19 THz interlayer RMSE") — against the probe it is 0.08 / 0.08 / 0.17 / 0.11
  THz soft (v5) and 0.00 / 0.04 / 0.13 / 0.09 THz soft (v6, from K).
* Model vs DFT, corrected: v5 K_shear is 15–40 % too soft (not 2.3–3.5×), v6 is within 2 % (MoS2_3R), 10 % (WS2) and 30 %
  (both Te heterobilayers, which the pilot scan rows sample as well — those two also keep the largest E_rel RMS).

**v6 pilot model (`v6_regscan_pilot4/`, job 3235371; config `nequix-healthy-2d-pft-v6-regscan-pilot4`, train 3235364).**
E_rel RMS over the 53 scan configs per bilayer 64 / 53 / 80 / 69 meV (v5) → 27 / 20 / 46 / 47 meV (v6); corrugation
144 / 133 / 169 / 188 → 186 / 162 / 203 / 208 vs DFT 214 / 180 / 258 / 263 (−13 / −10 / −21 / −21 %); K_shear in the table above
(+27 / +19 / +18 / +9 %). Kzz(ft+D3) rose to 0.70 / 0.67 / 0.68 / 0.69 vs DFT+D3 curve 0.50 / 0.58 / 0.66 / 0.64 — the breathing
got stiffer than it should (v5 0.58 / 0.62 / 0.64 / 0.69), which the probe breathing (1.21 / 1.05 / 1.19 / 0.93 THz vs v6
1.44 / 1.12 / 1.21 / 0.97) confirms. Elsewhere: all-48 fixed-geometry RMSE 0.052 vs v5 0.051 (20/48 wins, no regression beyond
noise; novel-pairing 0.068 vs 0.064), Γ eval vs the reference labels 0.181 vs 0.191 (32/42 better than v5, 40/42 beat omat-1),
twisted MoS2 m2 relaxpos clean for the first time (Γ pair +0.005, 0 imaginary), m1 relaxpos unchanged (−0.14), m1 fixed worse
(−0.27) — details in `../twisted/README.md`. Not promoted: the reference-label problem above has to be settled first.
