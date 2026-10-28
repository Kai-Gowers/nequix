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
