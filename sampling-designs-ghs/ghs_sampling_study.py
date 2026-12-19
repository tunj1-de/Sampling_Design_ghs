"""
Sampling designs compared on real data: Nigeria GHS-Panel (NBS / World Bank)
----------------------------------------------------------------------------
Population  : households of one survey wave (default: wave 4, post-planting visit)
Variable    : weekly food purchases per person (NGN), built from the food
              consumption module (nup_pp_mod_q.csv, column hq_04) and household
              size from the roster (nup_pp_mod_a_b.csv)
Strata      : zone x sector (urban/rural)
Clusters    : enumeration areas (EAs)

Designs compared (about the same number of households each):
  1. Simple random sampling (SRS)
  2. Proportional stratified sampling
  3. One-stage cluster sampling of EAs (ratio estimator, unequal cluster sizes)

Run:   python ghs_sampling_study.py "C:\\path\\to\\NGA_2010-2019_NUPD_v01_M_CSV"
Only aggregate results are saved. No household-level data is written to disk.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ settings
FOLDER = sys.argv[1] if len(sys.argv) > 1 else r"PASTE_PATH_HERE"
WAVE = 4            # 1 to 4
VISIT = 1           # post-planting visit
# The questionnaire layout changed in wave 4: value of food purchases (NGN) is in
# hq_10 for wave 4 and in hq_04 for waves 1-3.
VALUE_COL = "hq_10" if WAVE == 4 else "hq_04"
N_SAMPLE = 500      # households per sample in the main experiment
REPS = 5000         # repeated samples in the main experiment
SIZES = [100, 200, 400, 600, 800, 1000]
SWEEP_REPS = 1500
OUT = "results_ghs"
SEED = 2026
Z95 = 1.959964

if "PASTE_PATH_HERE" in FOLDER or not os.path.isdir(FOLDER):
    sys.exit("Folder not found. Put the path of the data folder in quotes after the script name, "
             "or edit the FOLDER line at the top of this file.")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)


def tcrit(df, z=Z95):
    """95% two-sided t critical value (Cornish-Fisher expansion, accurate for df >= 5)."""
    df = np.asarray(df, dtype=float)
    return (z + (z**3 + z) / (4 * df)
            + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


# --------------------------------------------------------------- 1. load data
print("Loading roster ...")
roster = pd.read_csv(
    os.path.join(FOLDER, "nup_pp_mod_a_b.csv"),
    usecols=["wave", "visit", "zone", "state", "sector", "ea", "hhid", "indiv"],
    low_memory=False)
roster = roster[(roster["wave"] == WAVE) & (roster["visit"] == VISIT)]
if roster.empty:
    sys.exit(f"No roster rows for wave {WAVE}, visit {VISIT}.")

hh = (roster.groupby("hhid")
      .agg(zone=("zone", "first"), state=("state", "first"),
           sector=("sector", "first"), ea=("ea", "first"),
           size=("indiv", "nunique"))
      .reset_index())

print("Loading food module (large file, please wait) ...")
cols = ["wave", "visit", "hhid", VALUE_COL]
parts = []
seen = set()
for ch in pd.read_csv(os.path.join(FOLDER, "nup_pp_mod_q.csv"), usecols=cols,
                      chunksize=300_000, low_memory=False):
    seen.update(map(tuple, ch[["wave", "visit"]].drop_duplicates().to_numpy()))
    parts.append(ch[(ch["wave"] == WAVE) & (ch["visit"] == VISIT)])
q = pd.concat(parts)
if q.empty:
    sys.exit(f"No food rows for wave {WAVE}, visit {VISIT}. Available (wave, visit): {sorted(seen)}")

if q[VALUE_COL].notna().sum() == 0:
    sys.exit(f"Column {VALUE_COL} is empty for wave {WAVE}. Check the wave/column choice.")
spend = q.groupby("hhid")[VALUE_COL].sum().rename("food_spend")   # NaN items count as 0
hh = hh.merge(spend, on="hhid", how="inner")
hh = hh[hh["size"] >= 1].copy()
hh["y"] = hh["food_spend"] / hh["size"]          # weekly food purchases per person

hh["cluster"] = hh["state"].astype(str) + "_" + hh["ea"].astype(str)
hh["stratum"] = hh["zone"].astype(str) + "_" + hh["sector"].astype(str)

y_all = hh["y"].to_numpy(dtype=float)
N = len(y_all)
TRUE = y_all.mean()

# ------------------------------------------------------- 2. population structure
strata_vals = {s: g["y"].to_numpy(float) for s, g in hh.groupby("stratum")}
Nh = {s: len(v) for s, v in strata_vals.items()}

cl = hh.groupby("cluster")["y"].agg(["sum", "size", "mean"])
T = cl["sum"].to_numpy(float)       # cluster totals
MSZ = cl["size"].to_numpy(float)    # cluster sizes
MCL = len(cl)
MBAR = N / MCL                      # mean cluster size (known)

# intra-cluster correlation (one-way ANOVA estimator)
n0 = (N - (MSZ**2).sum() / N) / (MCL - 1)
msb = (MSZ * (cl["mean"].to_numpy(float) - TRUE) ** 2).sum() / (MCL - 1)
within_ss = ((hh["y"] - hh.groupby("cluster")["y"].transform("mean")) ** 2).sum()
msw = within_ss / (N - MCL)
RHO = (msb - msw) / (msb + (n0 - 1) * msw)
DEFF_THEORY = 1 + (MBAR - 1) * RHO

diag = []
diag.append(f"Wave {WAVE}, visit {VISIT}")
diag.append(f"Households (population) N = {N}")
diag.append(f"Enumeration areas (clusters) = {MCL}, mean cluster size = {MBAR:.2f}")
diag.append(f"Strata (zone x sector) = {len(strata_vals)}; smallest stratum = {min(Nh.values())} households")
diag.append(f"Variable: weekly food purchases per person (NGN), value column used: {VALUE_COL}")
diag.append(f"  mean = {TRUE:,.0f} | median = {np.median(y_all):,.0f} | "
            f"99th pct = {np.percentile(y_all, 99):,.0f} | max = {y_all.max():,.0f}")
diag.append(f"  share of households with zero purchases = {(y_all == 0).mean():.3f}")
diag.append(f"Intra-cluster correlation rho = {RHO:.3f}")
diag.append(f"Theoretical design effect for clusters, 1 + (Mbar-1)*rho = {DEFF_THEORY:.2f}")
print("\n".join(diag))


# ------------------------------------------------------------------ 3. designs
def srs(n):
    s = y_all[rng.choice(N, n, replace=False)]
    return s.mean(), (1 - n / N) * s.var(ddof=1) / n, n, None


_alloc_cache = {}


def allocation(n):
    if n in _alloc_cache:
        return _alloc_cache[n]
    raw = {h: n * Nh[h] / N for h in Nh}
    nh = {h: int(np.floor(v)) for h, v in raw.items()}
    short = n - sum(nh.values())
    for h in sorted(raw, key=lambda k: raw[k] - nh[k], reverse=True)[:short]:
        nh[h] += 1
    nh = {h: max(2, min(v, Nh[h])) for h, v in nh.items()}
    _alloc_cache[n] = nh
    return nh


def stratified(n):
    nh = allocation(n)
    est = var = 0.0
    for h, vals in strata_vals.items():
        s = vals[rng.choice(Nh[h], nh[h], replace=False)]
        w = Nh[h] / N
        est += w * s.mean()
        var += w**2 * (1 - nh[h] / Nh[h]) * s.var(ddof=1) / nh[h]
    return est, var, sum(nh.values()), None


def cluster(n):
    m = max(3, int(round(n / MBAR)))
    idx = rng.choice(MCL, m, replace=False)
    t, mi = T[idx], MSZ[idx]
    r = t.sum() / mi.sum()                       # ratio estimator of the mean
    var = (1 - m / MCL) / (m * MBAR**2) * ((t - r * mi) ** 2).sum() / (m - 1)
    return r, var, mi.sum(), m - 1


DESIGNS = {"SRS": srs, "Stratified": stratified, "Cluster": cluster}


def run(n, reps, with_extras=True):
    res = {}
    for name, f in DESIGNS.items():
        est = np.empty(reps)
        var = np.empty(reps)
        nr = np.empty(reps)
        df = np.empty(reps)
        for i in range(reps):
            e, v, k, d = f(n)
            est[i], var[i], nr[i] = e, v, k
            df[i] = np.nan if d is None else d
        se = np.sqrt(var)

        def pack(crit):
            lo, hi = est - crit * se, est + crit * se
            return dict(
                bias=est.mean() - TRUE,
                se_empirical=est.std(ddof=1),
                rmse=np.sqrt(((est - TRUE) ** 2).mean()),
                coverage=((lo <= TRUE) & (TRUE <= hi)).mean(),
                avg_ci_width=(hi - lo).mean(),
                avg_n=nr.mean(),
                estimates=est)

        if name == "Cluster":
            res["Cluster (z interval)"] = pack(Z95)
            res["Cluster (t interval)"] = pack(tcrit(df))
        else:
            res[name] = pack(Z95)
    return res


# ------------------------------------------------------ 4. main experiment
print(f"\nMain experiment: n = {N_SAMPLE}, {REPS} samples per design ...")
main = run(N_SAMPLE, REPS)
summary = pd.DataFrame({k: {m: v[m] for m in
                            ["avg_n", "bias", "se_empirical", "rmse", "coverage", "avg_ci_width"]}
                        for k, v in main.items()}).T
summary["design_effect"] = (summary["se_empirical"] ** 2) / (summary.loc["SRS", "se_empirical"] ** 2)
summary.round(4).to_csv(os.path.join(OUT, "results_summary.csv"))
print(summary.round(3).to_string())
print(f"\nEmpirical cluster design effect = {summary.loc['Cluster (t interval)', 'design_effect']:.2f} "
      f"(theory {DEFF_THEORY:.2f})")

diag.append("")
diag.append(f"Empirical cluster design effect = {summary.loc['Cluster (t interval)', 'design_effect']:.2f}")
diag.append(f"Empirical stratified design effect = {summary.loc['Stratified', 'design_effect']:.2f}")
diag.append("")
diag.append(summary.round(3).to_string())

# ------------------------------------------------------ 5. sample-size sweep
print("\nSample-size experiment ...")
rows = []
for n in SIZES:
    r = run(n, SWEEP_REPS)
    for name in ["SRS", "Stratified", "Cluster (t interval)"]:
        rows.append((n, name.replace(" (t interval)", ""), r[name]["se_empirical"]))
sweep = pd.DataFrame(rows, columns=["n", "design", "se_empirical"])
sweep.round(3).to_csv(os.path.join(OUT, "results_by_sample_size.csv"), index=False)

# ------------------------------------------------------------------ 6. charts
COL = {"SRS": "#4C78A8", "Stratified": "#54A24B", "Cluster": "#E45756",
       "Cluster (z interval)": "#F2A6A5", "Cluster (t interval)": "#E45756"}
LABEL = "weekly food purchases per person (NGN)"

fig, ax = plt.subplots(figsize=(8, 5))
for name in ["SRS", "Stratified", "Cluster (t interval)"]:
    ax.hist(main[name]["estimates"], bins=60, alpha=0.55, density=True,
            color=COL[name], label=name.replace(" (t interval)", ""))
ax.axvline(TRUE, color="black", ls="--", label="True mean")
ax.set_xlabel(f"Estimated mean {LABEL}")
ax.set_ylabel("Density")
ax.set_title(f"Sampling distribution of the mean (n about {N_SAMPLE}, {REPS:,} samples)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart_sampling_distributions.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
for name in ["SRS", "Stratified", "Cluster"]:
    d = sweep[sweep["design"] == name]
    ax.plot(d["n"], d["se_empirical"], marker="o", color=COL[name], label=name)
ax.set_xlabel("Sample size (households)")
ax.set_ylabel("Standard error of the mean (NGN)")
ax.set_title("Precision vs sample size")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart_precision_vs_n.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
names = list(summary.index)
ax.bar(names, summary["coverage"] * 100, color=[COL[k] for k in names])
ax.axhline(95, color="black", ls="--")
ax.set_ylim(max(0, summary["coverage"].min() * 100 - 5), 100)
ax.set_ylabel("Coverage of 95% interval (%)")
ax.set_title("Do the 95% confidence intervals really cover 95%?")
plt.setp(ax.get_xticklabels(), rotation=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "chart_ci_coverage.png"), dpi=150)
plt.close(fig)

with open(os.path.join(OUT, "diagnostics.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(diag))

print(f"\nDone. Results saved in the folder: {OUT}")
