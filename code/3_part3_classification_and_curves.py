# PART 3 (Colab) - paste into a NEW cell BELOW the Part 2 cell, in the SAME session, and run it.
# Experiment 7: leave-one-pair-out classification on the sweep x time images (7 folds: N1 has no trial markers).
# Experiment 3: training-curve equivalence (conventional vs strips, same seed, same native backend).
# Saves after EVERY fold and resumes automatically if exp7_sweep_images_lopo.csv already exists in the results folder.
import os, numpy as np, pandas as pd, torch, matplotlib.pyplot as plt

FOLDS    = None      # None = all 7 folds; or e.g. [0, 1, 2, 3] in one session and [4, 5, 6] in the next
EPOCHS   = 10        # maximum epochs per model and fold
PATIENCE = 4         # early stopping on validation accuracy
BATCH    = 8
RUN_CURVES = True    # Experiment 3 after the folds

if "X" not in globals() or "meta" not in globals():
    X = np.load(f"{OUT}/sweep_images.npy", mmap_mode="r"); meta = pd.read_csv(f"{OUT}/sweep_meta.csv")
meta = meta.reset_index(drop=True)
csv = f"{OUT}/exp7_sweep_images_lopo.csv"
done = pd.read_csv(csv) if os.path.exists(csv) else pd.DataFrame(columns=["fold", "model"])
MODELS = [("SSCNN (strips, native)", "strips", True), ("Conventional (frozen BN)", "conv", False)]

folds = list(lopo_folds(meta))
print(f"{len(folds)} folds | images: {len(meta)} | already done: {len(done)} rows")
for fold, tr, va, te in folds:
    if FOLDS is not None and fold not in FOLDS: continue
    test_ids = sorted(meta.subject.iloc[te].unique())
    for name, mode, native in MODELS:
        if ((done.fold == fold) & (done.model == name)).any():
            print(f"fold {fold} {name}: already done, skipped"); continue
        r = train_eval(X, meta, tr, va, te, mode, native, epochs=EPOCHS, patience=PATIENCE, B=BATCH)
        row = dict(fold=fold, test_listeners=" + ".join(test_ids), model=name, n_train=len(tr), n_val=len(va), n_test=len(te), **r)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True); done.to_csv(csv, index=False)
        print(f"fold {fold} [{row['test_listeners']}] {name}: acc={r['acc']:.3f} sens={r['sens']:.3f} "
              f"spec={r['spec']:.3f} peak={r['peak_MB']} MB epoch={r['epoch_s']} s   (saved)")

if len(done):
    print("\n=== Experiment 7 summary (mean ± s.d. over folds) ===")
    print(done.groupby("model")[["acc", "sens", "spec", "peak_MB", "epoch_s"]].agg(["mean", "std"]).round(3).to_string())

if RUN_CURVES and not os.path.exists(f"{OUT}/exp3_training_curves.csv"):
    fold, tr, va, te = folds[0]
    torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.benchmark = False
    curves = {}
    with torch.backends.cudnn.flags(enabled=False):                 # same native backend for both runs
        for nm, md in [("conventional", "conv"), ("strips", "strips")]:
            curves[nm] = train_eval(X, meta, tr, va, te, md, native=True, log_steps=300, seed=0, B=BATCH)["losses"]
    torch.use_deterministic_algorithms(False)
    n = min(map(len, curves.values()))
    df = pd.DataFrame({"step": range(1, n + 1), "conventional": curves["conventional"][:n], "strips": curves["strips"][:n]})
    df["abs_diff"] = (df.conventional - df.strips).abs(); df.to_csv(f"{OUT}/exp3_training_curves.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(df.step, df.conventional, label="Conventional", lw=1.2); ax.plot(df.step, df.strips, "--", label="Strip streaming", lw=1.2)
    ax.set_xlabel("Training step"); ax.set_ylabel("Training loss"); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(f"{OUT}/exp3_training_curves.png", dpi=300)
    print(f"\nExperiment 3: max |loss difference| over {n} steps = {df.abs_diff.max():.2e}")

print("\nDownload from the results folder: exp7_sweep_images_lopo.csv, exp3_training_curves.csv, exp3_training_curves.png")
