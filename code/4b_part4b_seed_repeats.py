# =============================================================================
# PART 4b - Seed repeats: SSCNN vs the identical network trained conventionally (Kaggle, patient splits)
# Purpose: show how much of the SSCNN-vs-conventional difference is training randomness.
# Run AFTER Part 4 in the SAME session (it reuses SPLITS, MODELS and train_one from Part 4).
#   If Colab disconnected: run the main cell, then Part 4 again (it skips finished runs in seconds),
#   then this cell.
# 5 patient splits x 5 new seeds x 2 models = 50 short runs, about 25-40 minutes on a T4.
# Resumes after a disconnect.
# =============================================================================
import os, math, numpy as np, pandas as pd
from scipy import stats

PAIR = [m for m in MODELS if m[0].startswith("SSCNN") or m[0].startswith("ResNet-18, frozen BN")]
SEEDS = [101, 102, 103, 104, 105]
RES_B = f"{OUT}/exp9b_kaggle_seed_repeats_v3.csv"
done = pd.read_csv(RES_B) if os.path.exists(RES_B) else pd.DataFrame(columns=["split", "seed", "model"])
rows = done.to_dict("records")
for s, (tr, va, te) in enumerate(SPLITS):
    for seed in SEEDS:
        for name, factory, kind, B in PAIR:
            if ((done.split == s) & (done.seed == seed) & (done.model == name)).any(): continue
            r = train_one(factory, kind, B, tr, va, te, seed=seed)
            rows.append(dict(split=s, seed=seed, model=name, n_test=len(te), **r))
            pd.DataFrame(rows).to_csv(RES_B, index=False)
            print(f"split {s} seed {seed} | {name:36s} acc {r['acc']:.3f}  epochs {r['epochs']}")

df = pd.DataFrame(rows); df["acc_pct"] = 100 * df.acc.astype(float)
ss, cv = PAIR[0][0], PAIR[1][0]
# 1) seed-to-seed spread inside each split (same data, same model)
within = df.groupby(["split", "model"]).acc_pct.agg(["mean", "std", "min", "max"]).round(1)
print("\nAccuracy over 5 seeds within each split:\n", within.to_string())
# 2) split-level comparison of seed-averaged accuracy (unit = split, n = 5), Nadeau-Bengio corrected
m = df.groupby(["split", "model"]).acc_pct.mean().unstack()
d = (m[ss] - m[cv]).values; n = len(d)
n_te = df.groupby("split").n_test.first().mean(); n_tr = np.mean([len(t[0]) for t in SPLITS])
se = math.sqrt(1 / n + n_te / n_tr) * d.std(ddof=1); h = stats.t.ppf(0.975, n - 1) * se
p = 2 * stats.t.sf(abs(d.mean() / se), n - 1)
p1 = stats.t.sf((d.mean() + 2) / se, n - 1); p2 = stats.t.cdf((d.mean() - 2) / se, n - 1)
summary = [dict(model=k, acc_mean=round(df[df.model == k].acc_pct.mean(), 1),
                between_split_sd=round(m[k].std(ddof=1), 1),
                mean_within_split_seed_sd=round(df[df.model == k].groupby("split").acc_pct.std(ddof=1).mean(), 1),
                peak_MB=int(df[df.model == k].peak_MB.median()), epoch_s=round(df[df.model == k].epoch_s.median(), 2))
           for k in (ss, cv)]
save("exp9b_kaggle_seed_summary_v3", summary)
save("exp9b_kaggle_seed_stats_v3", [dict(comparison="SSCNN vs conventional (seed-averaged, 5 splits)",
     mean_diff_pp=round(d.mean(), 2), ci95_pp=f"{d.mean() - h:.2f} to {d.mean() + h:.2f}", P=round(p, 3),
     TOST_P_exploratory=round(max(p1, p2), 3),
     one_test_image_pp=round(100 / n_te, 1))])
print("Download: exp9b_kaggle_seed_repeats_v3.csv, exp9b_kaggle_seed_summary_v3.csv, exp9b_kaggle_seed_stats_v3.csv")
