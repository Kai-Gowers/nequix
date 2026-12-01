"""Compare v7 ablations (relhess, twm1) vs v7 split. Run from nequix/."""
import csv, os
import numpy as np

PC = "phonon_comparisons"
def rows(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else None

def group_means(p, col_ft, col_base, label):
    r = rows(p)
    if r is None:
        print(f"{label}: MISSING {p}"); return
    print(f"{label} ({p})")
    for g in ["train", "val", "holdout"]:
        s = [x for x in r if x["group"] == g]
        if not s: continue
        ft = np.array([float(x[col_ft]) for x in s]); b = np.array([float(x[col_base]) for x in s])
        print(f"  {g:8s} n={len(s):2d}  ablation {ft.mean():.4f}  v7 {b.mean():.4f}  wins {int((ft < b).sum())}/{len(s)}")

group_means(f"{PC}/v7_tmd_lrealf_relhess_omat_baresub_e20_eval/results.csv", "rmse_ft", "rmse_base", "relhess fixed-48")
group_means(f"{PC}/v7_tmd_lrealf_relhess_gamma_interlayer_d3/results.csv", "rmse_ft_interlayer", "rmse_base_interlayer", "relhess Gamma interlayer")
group_means(f"{PC}/v7_tmd_lrealf_plus_twm1_omat_baresub_e20_eval/results.csv", "rmse_ft", "rmse_base", "twm1 fixed-48")

cells = ["MoS2_twist_m1_near0", "MoS2_WS2_twist_m1_near0", "MoS2_twist_m2_near0", "MoS2_twist_m3_near0"]
print("\nTwisted: min freq (whole path) / Gamma lowest optical pair / RMSE vs DFT (all bands)")
for c in cells:
    for mode in ["fixed", "relaxpos"]:
        for tag in ["v7_lrealf", "v7_relhess", "v7_twm1"]:
            r = rows(f"{PC}/twisted/{c}/{mode}_{tag}/results.csv")
            if r is None: continue
            r = r[0]
            print(f"  {c:24s} {mode:8s} {tag:11s} min {float(r['ft_min_freq_THz']):+.4f}  Gpair {r['ft_gamma_optical_lowest3_THz']:22s}"
                  f" rmse {float(r['ft_dft_rmse_THz']):.4f}  rmse<2THz {float(r['ft_dft_rmse_below2THz_THz']):.4f}"
                  f"  DFT Gpair {r['ft_dft_gamma_optical_lowest3_THz']}")
