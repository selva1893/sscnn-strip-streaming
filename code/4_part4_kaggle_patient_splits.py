# =============================================================================
# PART 4 - Kaggle ABR images: re-run with PATIENT-LEVEL splits (Reviewer 2, comment 1)
# Run AFTER the main cell (0_main_sscnn.py with every RUN_* switch = False), in the same Colab session.
# Paste this WHOLE file into ONE new cell and run it.
#
# What it does
#   1. Finds the Kaggle ABR image dataset (downloads it with kagglehub, or uses a folder you give).
#   2. Uses the number at the start of each file name as the patient ID; all images of a patient
#      (both ears, repeats) go into the same subset.  Prints the grouping so you can check it.
#   3. Makes 5 random class-stratified 70:15:15 splits by patient (seeds 0-4) and checks there is no overlap.
#   4. Trains the 7 models of Table 5 on every split (protocol of Supplementary Note 4).
#   5. Writes per-split results, a summary table and the statistics (Holm, Nadeau-Bengio, exploratory TOST).
# Resumes automatically after a disconnect: finished (split, model) runs are kept in the CSV.
# Expected time on a T4: about 1-2 hours.
# =============================================================================
import os, re, glob, hashlib, math, time, copy, random, statistics
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

# ---- 1. dataset location ---------------------------------------------------------------------------
DATA_DIR = ""          # leave empty to download with kagglehub; or e.g. "/content/abr" (unzipped dataset)
                       # on Kaggle: "/kaggle/input/auditory-brainstem-response-abr-dataset"
if not DATA_DIR:
    try:
        import kagglehub
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=False)
        import kagglehub
    DATA_DIR = kagglehub.dataset_download("jafarsleman/auditory-brainstem-response-abr-dataset")
print("Dataset folder:", DATA_DIR)

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
files = [p for p in glob.glob(os.path.join(DATA_DIR, "**", "*"), recursive=True) if p.lower().endswith(EXT)]
print("image files found:", len(files))
# use the ORIGINAL images only: the "Augmented ABR" folder holds augmented copies of the originals
# (no patient numbers in their names); training on them would leak test patients into training.
files = [p for p in files if "augment" not in os.path.relpath(p, DATA_DIR).lower()]
print("original images kept:", len(files))
print("folders:", sorted({os.path.relpath(os.path.dirname(p), DATA_DIR) for p in files}))

def label_of(path):
    parts = [s.lower() for s in os.path.relpath(path, DATA_DIR).split(os.sep)[:-1]]
    for s in reversed(parts):                 # nearest folder that names a class
        if "abnormal" in s: return 1
        if "normal" in s: return 0            # also matches "normal hearing"
        if "loss" in s or "impair" in s or "hearing" in s: return 1
    return None

rows, seen = [], {}
for p in sorted(files):
    lab = label_of(p)
    if lab is None: continue
    try:
        img = Image.open(p).convert("L")
    except Exception:
        continue                                  # unreadable image
    h = hashlib.md5(open(p, "rb").read()).hexdigest()
    name = os.path.basename(p)
    m = re.match(r"\s*(\d+)", name)
    rows.append(dict(path=p, file=name, label=lab, md5=h, patient=m.group(1) if m else "name:" + os.path.splitext(name)[0]))
meta = pd.DataFrame(rows)
n_before = len(meta)
meta = meta.drop_duplicates("md5").reset_index(drop=True)        # identical copies in two folders count once
print(f"readable labelled images: {n_before}, after removing byte-identical copies: {len(meta)}")
print("(the paper used 186 readable images: 115 normal, 71 abnormal)")
print("class counts:", meta.label.value_counts().to_dict(), "(0 = normal, 1 = abnormal)")
print("patients:", meta.patient.nunique(), "| file names without a leading number:", meta.patient.str.startswith("name:").sum())
print("images per patient:", meta.groupby("patient").size().value_counts().sort_index().to_dict())
mixed = meta.groupby("patient").label.nunique(); mixed = mixed[mixed > 1]
print("patients with both classes (one ear normal, one abnormal):", len(mixed))
print(meta[["file", "label", "patient"]].head(12).to_string(index=False))
meta.to_csv(f"{OUT}/kaggle_patient_grouping.csv", index=False)

# ---- 2. images and 1D traces -----------------------------------------------------------------------
H2, W2 = 256, 512
def load(p):
    a = np.asarray(Image.open(p).convert("L").resize((W2, H2), Image.BILINEAR), dtype=np.float32) / 255.0
    if a.mean() > 0.5: a = 1.0 - a                 # dark trace on light paper -> bright trace on dark background
    return a

IMNET_MEAN, IMNET_STD = 0.449, 0.226                # grey-level ImageNet statistics expected by the pretrained 2D networks
X2 = np.stack([load(p) for p in meta.path])
def digitise(a):                                    # intensity-weighted centroid of the trace pixels per column
    w = np.clip(a - np.percentile(a, 90, axis=0, keepdims=True), 0, None)
    rows_ = np.arange(a.shape[0])[:, None]
    y = (w * rows_).sum(0) / np.maximum(w.sum(0), 1e-6)
    y = -(y - y.mean()); return (y - y.mean()) / (y.std() + 1e-6)
X1 = np.stack([digitise(a) for a in X2]).astype(np.float32)
X2 = ((X2 - IMNET_MEAN) / IMNET_STD).astype(np.float32)   # v3: normalise 2D inputs as for ImageNet pre-training
Y = meta.label.values.astype(np.int64)

# ---- 3. patient-level class-stratified splits --------------------------------------------------------
def patient_split(seed, frac=(0.70, 0.15, 0.15)):
    rng = np.random.default_rng(seed)
    g = meta.groupby("patient").label.agg(lambda s: int(round(s.mean())))   # patient class = majority class
    tr, va, te = [], [], []
    for c in (0, 1):
        pts = list(g[g == c].index); pts = [pts[i] for i in rng.permutation(len(pts))]
        n = len(pts); n_te = max(1, round(frac[2] * n)); n_va = max(1, round(frac[1] * n))
        te += pts[:n_te]; va += pts[n_te:n_te + n_va]; tr += pts[n_te + n_va:]
    idx = lambda P: np.where(meta.patient.isin(P))[0]
    a, b, c = idx(tr), idx(va), idx(te)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "patient in two subsets"
    return a, b, c
SPLITS = [patient_split(s) for s in range(5)]
for s, (a, b, c) in enumerate(SPLITS):
    print(f"split {s}: train {len(a)} / val {len(b)} / test {len(c)} images; test normal/abnormal = "
          f"{(Y[c] == 0).sum()}/{(Y[c] == 1).sum()}")

# ---- 4. models -----------------------------------------------------------------------------------------
tv = torchvision.models
def resnet18_standard():
    m = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT)
    old = m.conv1; m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.conv1.weight.data = old.weight.data.sum(1, keepdim=True)
    m.fc = nn.Linear(512, 2); return m
def efficientnet_b0():
    m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.DEFAULT)
    old = m.features[0][0]
    m.features[0][0] = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    m.features[0][0].weight.data = old.weight.data.sum(1, keepdim=True)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2); return m
class CNN1D(nn.Module):                              # four convolution blocks, kernel size 7
    def __init__(self):
        super().__init__(); L, c = [], 1
        for o in (32, 64, 128, 256):
            L += [nn.Conv1d(c, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]; c = o
        self.f = nn.Sequential(*L); self.fc = nn.Linear(256, 2)
    def forward(self, x): return self.fc(self.f(x).mean(-1))
class Block1D(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1 = nn.Conv1d(i, o, 7, s, 3, bias=False); self.b1 = nn.BatchNorm1d(o)
        self.c2 = nn.Conv1d(o, o, 7, 1, 3, bias=False); self.b2 = nn.BatchNorm1d(o)
        self.sc = nn.Identity() if (i == o and s == 1) else nn.Sequential(nn.Conv1d(i, o, 1, s, bias=False), nn.BatchNorm1d(o))
    def forward(self, x): return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))
class ResNet1D(nn.Module):                           # four residual stages
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 32, 7, 2, 3, bias=False), nn.BatchNorm1d(32), nn.ReLU())
        self.s = nn.Sequential(Block1D(32, 32, 1), Block1D(32, 64, 2), Block1D(64, 128, 2), Block1D(128, 256, 2))
        self.fc = nn.Linear(256, 2)
    def forward(self, x): return self.fc(self.s(self.stem(x)).mean(-1))

MODELS = [  # name, factory, input kind, batch size
    ("SSCNN (strips, h = 64)",         lambda: set_mode(build("resnet18", pretrained=True), "strips", native=False, h=64), "2d", 16),
    ("ResNet-18, frozen BN, conventional", lambda: set_mode(build("resnet18", pretrained=True), "conv"), "2d", 16),
    ("ResNet-18 (standard)",           resnet18_standard, "2d", 16),
    ("EfficientNet-B0",                efficientnet_b0, "2d", 16),
    ("Tile streaming (64 x 64)",       lambda: set_mode(build("resnet18", pretrained=True), "tiles", native=False, tile=(64, 64)), "2d", 16),
    ("1D CNN",                         CNN1D, "1d", 32),
    ("1D ResNet",                      ResNet1D, "1d", 32),
]

def train_one(factory, kind, B, tr, va, te, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); free()
    model = factory().to(DEV).train()
    X = X2 if kind == "2d" else X1
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    w = torch.tensor(np.bincount(Y[tr], minlength=2), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=(w.sum() / (2 * w.clamp_min(1))).to(DEV))
    def batch(idx): return torch.from_numpy(X[idx])[:, None].to(DEV), torch.from_numpy(Y[idx]).to(DEV)
    def evaluate(idx):
        model.eval(); pr = []
        with torch.no_grad():
            for k in range(0, len(idx), B): pr.append(model(batch(idx[k:k + B])[0]).argmax(1).cpu())
        model.train(); p = torch.cat(pr).numpy(); t = Y[idx]
        return dict(acc=float((p == t).mean()), sens=float(((p == 1) & (t == 1)).sum() / max(1, (t == 1).sum())),
                    spec=float(((p == 0) & (t == 0)).sum() / max(1, (t == 0).sum())))
    best, best_state, bad, ep_times = -1.0, None, 0, []
    torch.cuda.reset_peak_memory_stats(); rng = np.random.default_rng(seed)
    for ep in range(100):
        order = rng.permutation(tr); t0 = time.perf_counter()
        for k in range(0, len(order), B):
            idx = order[k:k + B]
            if len(idx) < 2: continue                 # batch norm needs at least two samples
            xb, yb = batch(idx)
            shape = (len(xb),) + (1,) * (xb.dim() - 1)
            xb = xb * torch.empty(shape, device=DEV).uniform_(0.9, 1.1) + 0.02 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True); crit(model(xb), yb).backward(); opt.step()
        torch.cuda.synchronize(); ep_times.append(time.perf_counter() - t0)
        v = evaluate(va)["acc"]; sched.step(v)
        if v > best: best, bad, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 15: break
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.load_state_dict(best_state); r = evaluate(te)
    r.update(epochs=ep + 1, epoch_s=round(statistics.median(ep_times), 2), peak_MB=round(peak))
    del model, opt; free(); return r

# ---- 5. run (resumable) ----------------------------------------------------------------------------------
RES = f"{OUT}/exp9_kaggle_patient_splits_v3.csv"   # v3: original images only, ImageNet-normalised 2D inputs
done = pd.read_csv(RES) if os.path.exists(RES) else pd.DataFrame(columns=["split", "model"])
results = done.to_dict("records")
for s, (tr, va, te) in enumerate(SPLITS):
    for name, factory, kind, B in MODELS:
        if ((done.split == s) & (done.model == name)).any(): continue
        t0 = time.time(); r = train_one(factory, kind, B, tr, va, te, seed=s)
        results.append(dict(split=s, model=name, n_train=len(tr), n_val=len(va), n_test=len(te), **r))
        pd.DataFrame(results).to_csv(RES, index=False)
        print(f"split {s} | {name:36s} acc {r['acc']:.3f}  sens {r['sens']:.2f}  spec {r['spec']:.2f}  "
              f"peak {r['peak_MB']} MB  ({time.time() - t0:.0f} s)")

# ---- 6. summary and statistics ---------------------------------------------------------------------------
from scipy import stats
df = pd.DataFrame(results); df["acc_pct"] = 100 * df.acc
n = df.split.nunique()
def ci(x):
    x = np.asarray(x, float); h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return x.mean() - h, x.mean() + h
summ = []
for name, _, _, _ in MODELS:
    d = df[df.model == name]; lo, hi = ci(d.acc_pct)
    summ.append(dict(model=name, acc_mean=round(d.acc_pct.mean(), 1), acc_sd=round(d.acc_pct.std(ddof=1), 1),
                     ci95=f"{lo:.1f} to {hi:.1f}", sens=round(d.sens.mean(), 2), spec=round(d.spec.mean(), 2),
                     peak_MB=int(d.peak_MB.median()), epoch_s=round(d.epoch_s.median(), 2)))
save("exp9_kaggle_patient_summary_v3", summ)

ref = MODELS[0][0]; n_te, n_tr = df.n_test.mean(), df.n_train.mean()
corr = 1 / n + n_te / n_tr                      # Nadeau-Bengio corrected variance factor
cmp_rows = []
for name, _, _, _ in MODELS[1:]:
    a = df[df.model == ref].sort_values("split").acc_pct.values; b = df[df.model == name].sort_values("split").acc_pct.values
    d = a - b; md, sd = d.mean(), d.std(ddof=1)
    se = math.sqrt(corr) * sd if sd > 0 else 1e-9
    tval = md / se; p = 2 * stats.t.sf(abs(tval), n - 1); h = stats.t.ppf(0.975, n - 1) * se
    row = dict(comparison=f"SSCNN vs {name}", mean_diff_pp=round(md, 2), ci95_pp=f"{md - h:.2f} to {md + h:.2f}",
               d_z=round(md / sd, 2) if sd > 0 else float("nan"), P=p)
    if name.startswith("ResNet-18, frozen BN"):   # exploratory TOST, margin +-2 pp (post hoc)
        p1 = stats.t.sf((md + 2) / se, n - 1); p2 = stats.t.cdf((md - 2) / se, n - 1); row["TOST_P_exploratory"] = round(max(p1, p2), 3)
    cmp_rows.append(row)
ps = np.array([r["P"] for r in cmp_rows]); order = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
for k, i in enumerate(order):
    run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
for r, a_ in zip(cmp_rows, adj): r["P"] = round(r["P"], 3); r["P_Holm"] = round(float(a_), 3)
save("exp9_kaggle_patient_stats_v3", cmp_rows)
print("Done. Download from", OUT, ": exp9_kaggle_patient_splits_v3.csv, exp9_kaggle_patient_summary_v3.csv,",
      "exp9_kaggle_patient_stats_v3.csv, kaggle_patient_grouping.csv")
