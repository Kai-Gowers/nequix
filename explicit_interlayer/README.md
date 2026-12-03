# explicit_interlayer — explicit interlayer potential (E_inter), go/no-go (2026-12-03)

Question: can a simple registry-dependent pair potential between layers, fitted only to the untwisted bare-PBE
registry scan, reproduce the twisted cells' interlayer (rigid-slide) stiffness that Nequix gets wrong (m1 sign error)?
If yes → build the split model E = Nequix(layer 1) + Nequix(layer 2) + E_inter + D3.

## Files
- `data.py` — reads the scan (`workflow/bilayer_examples_registry_scan6`, 42 bilayers × 89 configs) and the twisted
  MoS2 m1 rigid-slide statics from VASP into `cache/`. Verifies that every config is a rigid layer shift (2e-7 Å), so
  config-to-config energy differences and layer net forces are pure interlayer.
- `potential.py` — JAX potential: Kolmogorov–Crespi/ILP-style pair term between atoms in different layers
  (exponential repulsion × (ε + transverse KC term) − weak exponential attraction, 8 parameters per element pair,
  taper at 10 Å, layer normals = z). ASE-style calculator with forces and Hessian; `rigid_stiffness` direct.
- `fit.py` — fit on the 33 v7-train bilayers' scan only: centred energies, layer net forces, centred per-atom forces,
  optional low-energy weighting (`--e-scale`).
- `evaluate.py` — validation: rigid shear/breathing stiffness of the 42 untwisted bilayers vs the DFT force-constant
  labels. `--test`: twisted cells + m1 slide (held back until settings were frozen).
- `tests/test_potential.py` — 21 tests (FD forces/Hessian, ASR, invariances, extensivity, brute-force neighbour list,
  taper smoothness, rigid stiffness direct == Hessian projection). `uv run pytest explicit_interlayer/tests -q`
- `../sbatch/perlmutter/explicit_interlayer_fit.sbatch` — fit + validation on a GPU node (~5 min).

## Results (selected fit `fits/v2_ew050`, chosen on validation before the test was run)
Validation, untwisted rigid stiffness |error| mean (shear / breathing): train 6.5 % / 10.7 %, val 7.5 % / 10.8 %,
held-out pairings 6.4 % / 6.7 %. Worst for Te-containing bilayers; Mo/W/S bilayers 0–6 %. (ILP form without the KC
polynomial: shear −30 % everywhere.)

Test (never used in fitting or selection), twisted rigid stiffness, meV/Å⁴:

| cell | shear fit | shear DFT | err | breathing err |
|---|---|---|---|---|
| MoS2 m1 | 0.544 | 0.587 | −7 % | −1 % |
| MoS2_WS2 m1 | 0.497 | 0.644 | −23 % | 0 % |
| MoS2 m2 | 1.257 | 1.186 | +6 % | −1 % |
| MoS2_WS2 m2 | 1.156 | 1.118 | +3 % | 0 % |
| MoS2 m3 | 2.507 | 2.429 | +3 % | −1 % |

For comparison, Nequix m1 k_rigid: omat-1 / v7 ≈ −0.68, MAE co-train −0.03 (sign wrong / ~0) — and those models had
m1 in training. m1 slide (19 DFT statics): sign and size right — F at 0.1 Å −3.27 vs −3.62 meV/Å, bridge ΔE 5.4 vs
5.5 meV, hollow 7.0 vs 7.0 meV. Unselected fits give the same picture (m1 −2 %, m2 +10 %, MoS2_WS2 m1 −18 %).

## Limitations / open
- Γ shear needs ~1 % on k_rigid at m1 (k_relax 0.025 vs k_rigid 0.59); −7 % is not enough on its own. Whether the
  error cancels against the softening can only be seen in full split-model phonons.
- Per-atom forces: ~25 % residual in the within-layer pattern (pair form over-loads the metal / inner chalcogen).
  Irrelevant for rigid stiffness, relevant for the in-layer softening in the split model.
- Normals fixed to z (exact for flat layers and rigid slides; local normals needed for flexural modes).
- MoS2_WS2 m1 is the outlier (−23 %); its DFT label is PBE+D3 − analytic D3 (no direct bare label).

## No-retrain split check (`split_check.py`, job 62542426 → `split_check_v2_ew050/`)
E = existing Nequix (v7 / MAE co-train / omat-1) on each layer alone + E_inter (v2_ew050) + D3, exact Γ rigid-layer
analysis (same code as the DFT labels). Asserted: Nequix-per-layer adds nothing to k_rigid.
- Untwisted controls: Γ shear ≈ DFT for all three models (MoS2 2H 0.738 vs 0.723, 3R 0.769 vs 0.753, MoS2_WS2
  2H/3R 0.658/0.684 vs 0.654/0.680, WS2 2H 0.595 vs 0.590), incl. omat-1 (0.51 whole).
- Twisted Γ shear (THz; DFT | split | best whole model): m1 +0.028 | −0.06 | −0.124; MoS2_WS2 m1 +0.050 | −0.054 |
  −0.115; m2 +0.017 | −0.03…−0.04 | +0.078; MoS2_WS2 m2 +0.012 | −0.02 | +0.070; m3 +0.017 | −0.016…+0.032 | +0.050.
  Breathing ≈ exact. Nearly model-independent → the remaining error is E_inter's: softening too large
  (m1 0.70 vs 0.58, m2 1.32 vs 1.19 meV/Å⁴).

## Cross-layer force constants (`data.py --fc`, `fit.py --w-fc`)
Cross-layer blocks Φ(bottom, top) of the plain bare-PBE FCs are a pure interlayer target and set the softening.
v2_ew050 gets them only half right (relative error 0.50 on every split; per-atom load misdistributed, outer chalcogen
≈ 0 vs DFT ±17 meV/Å²). Fitting them (`fits/v3_fc{1,5,20,100}`) plateaus at 0.39 while untwisted shear error grows to
10–27 % → the pair form cannot represent them. Next: learned interlayer correction (see `learned/`).
