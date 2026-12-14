# =============================================================================
# SSCNN – additional experiments for the Traitement du Signal revision
# Run on Google Colab: Runtime > Change runtime type > T4 GPU. Results are saved to Google Drive.
# Paste this WHOLE file into ONE notebook cell (do not split it).
# Set the RUN_* switches below; every experiment writes a CSV to Google Drive (MyDrive/sscnn_results).
#
#   EXP 0  Exactness self-check (always runs first; stops everything if not exact)
#   EXP 1  Memory model: predicted vs measured peak memory      -> new Table (memory model)
#   EXP 2  Mixed precision (FP16): memory, time, exactness      -> new FP16 table
#   EXP 4  Re-run of Table 3/4 configurations in one session    -> fixes 217/213, 266/271 mismatch
#   EXP 6  Out-of-memory search: where only strips fit          -> new "fits / OOM" table
#   EXP 8  VGG-16 (early layers dominate memory)                -> extra rows for Table 3
#   EXP 7  Sweep x time images from PhysioNet raw data + LOPO classification
#   EXP 3  Training-curve equivalence (conventional vs strips, same seed)
# =============================================================================

# %% [setup]
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # needed for deterministic runs (EXP 3)
import gc, json, math, time, glob, random, statistics, copy
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from torch.utils.checkpoint import checkpoint

DEV = "cuda"
assert torch.cuda.is_available(), "Turn on the GPU: Runtime > Change runtime type > T4 GPU."
torch.backends.cuda.matmul.allow_tf32 = False      # match the paper: TF32 disabled
torch.backends.cudnn.allow_tf32 = False
try:                                                    # save results to Google Drive so they survive disconnects
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/sscnn_results"
except Exception:
    OUT = "/content/results"
os.makedirs(OUT, exist_ok=True)
print("Results folder:", OUT)
try:
    import wfdb                                         # PhysioNet reader (needed for Experiment 7 / Part 2)
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=False)
print("torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| cuDNN", torch.backends.cudnn.version(), "|", torch.cuda.get_device_name(0))

RUN_EXP1 = True    # memory model            (~20 min)
RUN_EXP2 = True    # FP16                    (~30 min)
RUN_EXP4 = True    # Table 3/4 re-run        (~20 min)
RUN_EXP6 = True    # OOM search              (~20 min)
RUN_EXP8 = True    # VGG-16                  (~20 min)
RUN_EXP7 = False   # sweep images + classification (hours; needs internet for PhysioNet + weights)
RUN_EXP3 = False   # training curves (needs EXP 7 data)

def save(name, rows):
    df = pd.DataFrame(rows); df.to_csv(f"{OUT}/{name}.csv", index=False)
    print(f"\n=== {name} ===\n{df.to_string(index=False)}\n"); return df

def free():
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()

# %% [model split: streamed group + conventionally executed remainder]
def _freeze_bn(mod):
    for m in mod.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            for p in m.parameters(): p.requires_grad_(False)

def _walk_geometry(group):
    """Analytic overlap o_G (Eq. 3), total stride S_G and top padding offset P along the longest path.
    Valid for the groups used here (no strided shortcut inside the group)."""
    layers, o, P, S = [], 0, 0, 1
    for m in group.modules():
        if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.AvgPool2d)):
            t = lambda v: v[0] if isinstance(v, (tuple, list)) else v
            k, s, p = t(m.kernel_size), t(m.stride), t(m.padding)
            d = t(getattr(m, "dilation", 1)) if not isinstance(m, nn.AvgPool2d) else 1
            ceil = bool(getattr(m, "ceil_mode", False))
            layers.append((k, s, p, d, ceil))
            o += d * (k - 1) * S; P += p * S; S *= s
    return dict(o=o, P=P, S=S, layers=layers)

def _out_len(L, layers):
    for k, s, p, d, ceil in layers:
        num = L + 2 * p - d * (k - 1) - 1
        L = (math.ceil(num / s) if ceil else num // s) + 1
    return L

class Split(nn.Module):
    """model = rest(group(x)); group can run conventionally, checkpointed, in strips or in tiles."""
    def __init__(self, group, rest):
        super().__init__()
        self.group, self.rest = group, rest
        _freeze_bn(self.group)
        self.geom = _walk_geometry(group)
        self.mode, self.h, self.tile, self.native, self.ckpt_parts = "conv", 64, (64, 64), False, True

    def train(self, mode=True):
        super().train(mode); _freeze_bn(self.group); return self

    def _group_fn(self, t):
        if self.native:
            with torch.backends.cudnn.flags(enabled=False):
                return self.group(t)
        return self.group(t)

    def _plan(self, L_in, core):
        g = self.geom; S, P, o = g["S"], g["P"], g["o"]
        L_out = _out_len(L_in, g["layers"]); q = max(1, core // S); plan = []
        for y0 in range(0, L_out, q):
            y1 = min(y0 + q, L_out)
            a = max(0, ((y0 * S - P) // S) * S)            # slice start aligned to the total stride
            b = min(L_in, (y1 - 1) * S - P + o + 1)        # last input row needed by output row y1-1
            off = a // S
            plan.append((a, b, y0 - off, y1 - off))
        return plan

    def _stream(self, x, core_h, core_w):
        H, W = x.shape[-2:]
        rows = []
        for a, b, c0, c1 in self._plan(H, core_h):
            if core_w is None:
                fn = lambda t, c0=c0, c1=c1: self._group_fn(t)[:, :, c0:c1, :]
                piece = checkpoint(fn, x[:, :, a:b, :], use_reentrant=False) if self.ckpt_parts else fn(x[:, :, a:b, :])
            else:
                cols = []
                for a2, b2, d0, d1 in self._plan(W, core_w):
                    fn = lambda t, c0=c0, c1=c1, d0=d0, d1=d1: self._group_fn(t)[:, :, c0:c1, d0:d1]
                    cols.append(checkpoint(fn, x[:, :, a:b, a2:b2], use_reentrant=False))
                piece = torch.cat(cols, dim=3)
            rows.append(piece)
        return torch.cat(rows, dim=2)

    def forward(self, x):
        if self.mode == "conv":   y = self.group(x)
        elif self.mode == "ckpt": y = checkpoint(self.group, x, use_reentrant=False)
        elif self.mode == "strips": y = self._stream(x, self.h, None)
        elif self.mode == "tiles":  y = self._stream(x, self.tile[0], self.tile[1])
        else: raise ValueError(self.mode)
        return self.rest(y)

def build(arch, in_ch=1, num_classes=2, pretrained=False):
    tv = torchvision.models
    if arch in ("resnet18", "resnet50"):
        w = {"resnet18": tv.ResNet18_Weights.DEFAULT, "resnet50": tv.ResNet50_Weights.DEFAULT}[arch] if pretrained else None
        m = getattr(tv, arch)(weights=w)
        old = m.conv1; m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        if pretrained: m.conv1.weight.data = old.weight.data.sum(1, keepdim=True)   # as in the paper
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        group = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        rest = nn.Sequential(m.layer2, m.layer3, m.layer4, m.avgpool, nn.Flatten(1), m.fc)
    elif arch == "densenet121":
        m = tv.densenet121(weights=tv.DenseNet121_Weights.DEFAULT if pretrained else None); f = m.features
        old = f.conv0; f.conv0 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        if pretrained: f.conv0.weight.data = old.weight.data.sum(1, keepdim=True)
        group = nn.Sequential(f.conv0, f.norm0, f.relu0, f.pool0, f.denseblock1)
        rest = nn.Sequential(f.transition1, f.denseblock2, f.transition2, f.denseblock3, f.transition3,
                             f.denseblock4, f.norm5, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
                             nn.Linear(m.classifier.in_features, num_classes))
    elif arch == "vgg16":
        m = tv.vgg16(weights=tv.VGG16_Weights.DEFAULT if pretrained else None)
        old = m.features[0]; m.features[0] = nn.Conv2d(in_ch, 64, 3, 1, 1)
        if pretrained: m.features[0].weight.data = old.weight.data.sum(1, keepdim=True)
        m.classifier[6] = nn.Linear(4096, num_classes)
        group = m.features[:10]                                  # first two blocks (full and 1/2 resolution)
        rest = nn.Sequential(m.features[10:], m.avgpool, nn.Flatten(1), m.classifier)
    else:
        raise ValueError(arch)
    return Split(group, rest)

def set_mode(model, mode, native=False, h=64, tile=(64, 64)):
    model.mode, model.native, model.h, model.tile = mode, native, h, tile
    return model

EXPECTED_OG = {"resnet18": 42, "resnet50": 34, "densenet121": 58}   # values reported in the paper
for a in ["resnet18", "resnet50", "densenet121", "vgg16"]:
    g = build(a).geom; print(f"{a:12s} o_G={g['o']:3d}  S_G={g['S']}  P={g['P']}")
    if a in EXPECTED_OG: assert g["o"] == EXPECTED_OG[a], f"{a}: overlap {g['o']} != paper {EXPECTED_OG[a]}"

# %% [EXP 0] exactness self-check
def rel(a, b): return (torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-300)).item()

def equivalence(arch, H, W, dtype, mode, native, h=64, tile=(64, 64), amp=False, B=2, seed=0):
    torch.manual_seed(seed)
    model = build(arch).to(DEV, dtype=dtype).train()
    for m in model.modules():
        if isinstance(m, nn.Dropout): m.p = 0.0                  # remove randomness (VGG classifier)
    x = torch.randn(B, 1, H, W, device=DEV, dtype=dtype)
    wts = torch.randn(B, 2, device=DEV, dtype=torch.float32 if amp else dtype)
    params = [p for p in model.parameters() if p.requires_grad]
    def run(md):
        set_mode(model, md, native=native, h=h, tile=tile)
        for p in params: p.grad = None
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
        (out.float() * wts).sum().backward()
        return out.detach().float(), torch.cat([p.grad.reshape(-1).float() for p in params])
    o_ref, g_ref = run("conv"); o, g = run(mode)
    r = dict(arch=arch, input=f"{H}x{W}", precision="FP16-AMP" if amp else str(dtype).split(".")[-1],
             strategy=mode, backend="native" if native else "cuDNN", h=h if mode == "strips" else (tile if mode == "tiles" else ""),
             rel_out=rel(o_ref, o), max_abs_out=(o_ref - o).abs().max().item(), rel_grad=rel(g_ref, g))
    del model, x; free(); return r

rows = []
for arch in ["resnet18", "resnet50", "densenet121", "vgg16"]:
    for (H, W) in [(256, 512), (251, 509)]:
        for native in [False, True]:
            rows.append(equivalence(arch, H, W, torch.float64, "strips", native, h=64))
            rows.append(equivalence(arch, H, W, torch.float64, "tiles", native, tile=(64, 64)))
eq = save("exp0_exactness_fp64", rows)
if (eq[["rel_out", "rel_grad"]].max().max()) > 1e-10:
    raise SystemExit("STOP: the strip/tile engine is not exact (FP64 error > 1e-10). Send me this table.")
print("Exactness confirmed in FP64 for all architectures, sizes and backends.")

# %% [benchmark harness]
def bench(arch, mode, B, H, W, native=False, h=64, tile=(64, 64), amp=False, steps=10, warm=3, seed=0):
    torch.manual_seed(seed); free()
    r = dict(arch=arch, strategy=mode, backend="native" if native and mode in ("strips", "tiles") else "cuDNN",
             precision="FP16-AMP" if amp else "FP32", input=f"{H}x{W}", B=B,
             h=h if mode == "strips" else "", tile=f"{tile[0]}x{tile[1]}" if mode == "tiles" else "")
    model = opt = x = y = None
    try:
        model = set_mode(build(arch).to(DEV).train(), mode, native, h, tile)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        x = torch.randn(B, 1, H, W, device=DEV); y = torch.randint(0, 2, (B,), device=DEV)
        def step():
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        for _ in range(warm): step()
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = []
        for _ in range(steps):
            t0 = time.perf_counter(); step(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        r.update(alloc_MB=round(torch.cuda.max_memory_allocated() / 2**20), reserved_MB=round(torch.cuda.max_memory_reserved() / 2**20),
                 step_ms=round(statistics.median(ts), 1), status="ok")
    except torch.cuda.OutOfMemoryError:
        r.update(alloc_MB=None, reserved_MB=None, step_ms=None, status="OOM")
    finally:
        del model, opt, x, y; free()
    return r

def bench_rep(*a, repeats=3, **k):
    rs = [bench(*a, **k) for _ in range(repeats)]
    ok = [r for r in rs if r["status"] == "ok"]
    if not ok: return rs[0]
    out = dict(ok[0]); out["alloc_MB"] = statistics.median([r["alloc_MB"] for r in ok])
    out["reserved_MB"] = statistics.median([r["reserved_MB"] for r in ok])
    out["step_ms"] = round(statistics.median([r["step_ms"] for r in ok]), 1); out["repeats"] = len(ok)
    return out

# %% [EXP 1] memory model: predicted (Eqs. 9-11) vs measured
def memory_terms(arch, B, H, W, h=64):
    free(); model = build(arch).to(DEV).train()
    train_p = [p for p in model.parameters() if p.requires_grad]
    nbytes = lambda ps: sum(p.numel() * p.element_size() for p in ps)
    M0 = nbytes(model.parameters()) + 3 * nbytes(train_p)          # weights + grads + two AdamW moments
    x = torch.randn(B, 1, H, W, device=DEV); XG = x.numel() * x.element_size()
    g_train = [p for p in model.group.parameters() if p.requires_grad]
    r_train = [p for p in model.rest.parameters() if p.requires_grad]
    # A_G: group forward + backward on full maps
    torch.cuda.synchronize(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    out = model.group(x); out.float().sum().backward()
    AG = torch.cuda.max_memory_allocated() - base - nbytes(g_train)
    shape = out.shape; del out
    for p in model.parameters(): p.grad = None
    free()
    # A_R: remainder forward + backward, including the group output and its gradient
    base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(): yg = model.group(x)
    yg.requires_grad_(True)
    F.cross_entropy(model.rest(yg), torch.randint(0, 2, (B,), device=DEV)).backward()
    AR = torch.cuda.max_memory_allocated() - base - nbytes(r_train)
    g = model.geom; q = max(1, h // g["S"])
    frac = min(1.0, (q * g["S"] + g["o"]) / H)
    del yg, x, model; free()
    MB = lambda v: v / 2**20
    pred = dict(conv=MB(M0 + AG + AR), ckpt=MB(M0 + XG + max(AR, AG)), strips=MB(M0 + XG + max(AR, frac * AG)))
    return dict(M0=MB(M0), XG=MB(XG), AG=MB(AG), AR=MB(AR), strip_frac=frac), pred

if RUN_EXP1:
    rows = []
    cfgs = [("resnet18", 256, 512, [8, 16]), ("resnet18", 512, 1024, [4, 8]), ("resnet18", 1024, 2048, [1, 2]),
            ("resnet50", 256, 512, [8, 16]), ("resnet50", 512, 1024, [4, 8]), ("resnet50", 1024, 2048, [1, 2]),
            ("densenet121", 256, 512, [16]), ("vgg16", 256, 512, [8, 16]), ("vgg16", 512, 1024, [4])]
    for arch, H, W, Bs in cfgs:
        for B in Bs:
            terms, pred = memory_terms(arch, B, H, W)
            for mode in ["conv", "ckpt", "strips"]:
                m = bench_rep(arch, mode, B, H, W, native=True, repeats=2)
                meas = m["alloc_MB"]
                rows.append(dict(arch=arch, input=f"{H}x{W}", B=B, strategy=mode,
                                 **{k: round(v, 1) if isinstance(v, float) else v for k, v in terms.items()},
                                 predicted_MB=round(pred[mode]), measured_MB=meas,
                                 error_pct=None if meas is None else round(100 * (pred[mode] - meas) / meas, 1)))
    save("exp1_memory_model", rows)

# %% [EXP 2] mixed precision (FP16 autocast + GradScaler)
if RUN_EXP2:
    rows = []
    for arch in ["resnet18", "resnet50", "densenet121"]:
        for (H, W) in [(256, 512), (251, 509)]:
            rows.append(equivalence(arch, H, W, torch.float32, "strips", True, amp=True))
    save("exp2a_exactness_fp16", rows)
    rows = []
    for arch, H, W, B in [("resnet18", 256, 512, 16), ("resnet50", 256, 512, 16), ("densenet121", 256, 512, 16),
                          ("resnet18", 512, 1024, 8), ("resnet18", 1024, 2048, 2), ("resnet50", 1024, 2048, 2)]:
        for amp in [False, True]:
            for mode, native in [("conv", False), ("ckpt", False), ("strips", True), ("tiles", True)]:
                rows.append(bench_rep(arch, mode, B, H, W, native=native, amp=amp, repeats=3))
    save("exp2b_fp16_vs_fp32", rows)

# %% [EXP 4] Table 3/4 configurations re-run in one session (3 repeats, medians)
if RUN_EXP4:
    rows = []
    for H, W, B in [(256, 512, 16), (512, 1024, 4)]:
        rows.append(bench_rep("resnet18", "conv", B, H, W, repeats=3))
        rows.append(bench_rep("resnet18", "ckpt", B, H, W, repeats=3))
        rows.append(bench_rep("resnet18", "strips", B, H, W, native=True, h=64, repeats=3))
        for t in [(64, 64), (128, 128), (192, 192), (128, 256), (256, 256)]:
            rows.append(bench_rep("resnet18", "tiles", B, H, W, native=True, tile=t, repeats=3))
    df = save("exp4_table3_table4_rerun", rows)
    print("Use these values for BOTH Table 3 and Table 4 so the shared configurations match.")

# %% [EXP 6] out-of-memory search: where only strips fit on a 16 GB T4
if RUN_EXP6:
    rows = []
    for arch in ["resnet18", "vgg16"]:
        for H, W in [(1024, 2048), (2048, 4096)]:
            for B in [1, 2, 4, 8, 16]:
                res = {m: bench(arch, m, B, H, W, native=(m == "strips"), steps=3, warm=1) for m in ["conv", "ckpt", "strips"]}
                for r in res.values(): rows.append(r)
                st = {m: r["status"] for m, r in res.items()}
                print(arch, H, W, B, st)
                if all(s == "OOM" for s in st.values()): break      # larger batches will not fit either
    df = save("exp6_oom_search", rows)
    piv = df.pivot_table(index=["arch", "input", "B"], columns="strategy", values="alloc_MB", aggfunc="first")
    print("Rows where conventional and checkpointing are OOM but strips fit = the key result:\n", piv)

# %% [EXP 8] VGG-16: architecture whose early layers dominate memory
if RUN_EXP8:
    rows = []
    for H, W, Bs in [(256, 512, [8, 16]), (512, 1024, [4]), (1024, 2048, [1])]:
        for B in Bs:
            for mode, native in [("conv", False), ("ckpt", False), ("strips", True), ("tiles", True)]:
                rows.append(bench_rep("vgg16", mode, B, H, W, native=native, repeats=2))
    save("exp8_vgg16", rows)

# %% [EXP 7] sweep x time images from the raw PhysioNet recordings + leave-one-pair-out classification
# Each image: R consecutive single sweeps as rows and time samples as columns (strips run along the sweep axis).
SWEEPS_PER_IMAGE = 512        # image height (rows = sweeps)
IMAGE_WIDTH      = 2048       # image width (time samples after resampling)
EPOCH_PERIODS    = 2          # epoch length in stimulus periods (the paper used 2 x 2002 samples)
DATA_DIR = "/content/physionet"

def subject_of(record_name, database):
    """EDIT IF NEEDED: must return one ID per listener (8 in each database)."""
    import re
    m = re.match(r"([A-Za-z]+\d+)", os.path.basename(record_name))
    return f"{database}:{m.group(1) if m else os.path.basename(record_name)}"

def onsets_of(path, rec):
    import wfdb
    base = os.path.splitext(path)[0]
    for ext in sorted({os.path.splitext(f)[1][1:] for f in glob.glob(base + ".*")} - {"dat", "hea", "mat"}):
        try:
            ann = wfdb.rdann(base, ext)
            if len(ann.sample) > 10: return np.asarray(ann.sample), None
        except Exception:
            pass
    names = [n.lower() for n in rec.sig_name]
    for i, n in enumerate(names):
        if any(k in n for k in ("trig", "stim", "marker", "event")):
            t = rec.p_signal[:, i]; thr = (np.nanmax(t) + np.nanmin(t)) / 2
            return np.flatnonzero((t[1:] > thr) & (t[:-1] <= thr)) + 1, i
    return None, None

def build_sweep_images():
    import wfdb
    from scipy.signal import butter, sosfiltfilt
    for db in ["earndb", "earh"]:
        d = f"{DATA_DIR}/{db}"
        if not glob.glob(f"{d}/*.hea"):
            os.makedirs(d, exist_ok=True); wfdb.dl_database(db, d)
    imgs, meta = [], []
    for db, label in [("earndb", 0), ("earh", 1)]:
        for hea in sorted(glob.glob(f"{DATA_DIR}/{db}/**/*.hea", recursive=True)):
            path = hea[:-4]
            try:
                rec = wfdb.rdrecord(path)
            except Exception as e:
                print("skip (unreadable)", path, e); continue
            on, trig_ch = onsets_of(hea, rec)
            if on is None or len(on) < SWEEPS_PER_IMAGE:
                print("skip (no stimulus markers)", path); continue
            ch = next(i for i in range(rec.p_signal.shape[1]) if i != trig_ch)
            sig = np.nan_to_num(rec.p_signal[:, ch].astype(np.float64))
            fs = rec.fs
            if fs > 6000:
                sig = sosfiltfilt(butter(2, [100, 3000], btype="band", fs=fs, output="sos"), sig)
            L = int(np.median(np.diff(on))) * EPOCH_PERIODS
            on = on[on + L <= len(sig)]
            ep = np.stack([sig[o:o + L] for o in on])
            pk = np.abs(ep).max(1); ep = ep[pk <= 3 * np.median(pk)]          # artefact rejection as in the paper
            x_old = np.linspace(0, 1, L); x_new = np.linspace(0, 1, IMAGE_WIDTH)
            for k in range(len(ep) // SWEEPS_PER_IMAGE):
                block = ep[k * SWEEPS_PER_IMAGE:(k + 1) * SWEEPS_PER_IMAGE]
                img = np.stack([np.interp(x_new, x_old, r) for r in block])
                img = (img - img.mean()) / (img.std() + 1e-12)
                imgs.append(img.astype(np.float16))
                meta.append(dict(record=os.path.basename(path), db=db, label=label, subject=subject_of(path, db), block=k))
    X = np.stack(imgs); meta = pd.DataFrame(meta)
    np.save(f"{OUT}/sweep_images.npy", X); meta.to_csv(f"{OUT}/sweep_meta.csv", index=False)
    print("images:", X.shape, "| per database:", meta.groupby("db").size().to_dict(),
          "| subjects:", meta.groupby("db")["subject"].nunique().to_dict())
    print(meta.groupby(["db", "subject"]).size())
    return X, meta

def lopo_folds(meta):
    """8 folds: fold i tests the i-th normal and i-th hearing-impaired listener; the next pair validates."""
    nh = sorted(meta.loc[meta.db == "earndb", "subject"].unique()); hi = sorted(meta.loc[meta.db == "earh", "subject"].unique())
    n = min(len(nh), len(hi)); assert n >= 3, "need at least 3 listeners per group; check subject_of()"
    for i in range(n):
        j = (i + 1) % n
        test = {nh[i], hi[i]}; val = {nh[j], hi[j]}
        yield i, meta.index[~meta.subject.isin(test | val)].values, meta.index[meta.subject.isin(val)].values, meta.index[meta.subject.isin(test)].values

def train_eval(X, meta, tr, va, te, mode, native, epochs=30, patience=8, B=8, seed=0, log_steps=None):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); free()
    model = set_mode(build("resnet18", pretrained=True).to(DEV).train(), mode, native=native, h=64)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    y_all = torch.tensor(meta.label.values)
    w = torch.tensor(np.bincount(meta.label.values[tr], minlength=2), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=(w.sum() / (2 * w)).to(DEV))
    batch = lambda idx: (torch.from_numpy(X[idx].astype(np.float32))[:, None].to(DEV), y_all[idx].to(DEV))
    def evaluate(idx):
        model.eval(); pr = []
        with torch.no_grad():
            for k in range(0, len(idx), B):
                xb, _ = batch(idx[k:k + B]); pr.append(model(xb).argmax(1).cpu())
        model.train(); p = torch.cat(pr).numpy(); t = meta.label.values[idx]
        return dict(acc=(p == t).mean(), sens=((p == 1) & (t == 1)).sum() / max(1, (t == 1).sum()),
                    spec=((p == 0) & (t == 0)).sum() / max(1, (t == 0).sum()))
    best, best_state, bad, losses, ep_times = -1, None, 0, [], []
    torch.cuda.reset_peak_memory_stats(); rng = np.random.default_rng(seed)
    for ep in range(epochs):
        order = rng.permutation(tr); t0 = time.perf_counter()
        for k in range(0, len(order), B):
            xb, yb = batch(order[k:k + B])
            xb = xb * torch.empty(len(xb), 1, 1, 1, device=DEV).uniform_(0.9, 1.1) + 0.02 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True); loss = crit(model(xb), yb); loss.backward(); opt.step()
            losses.append(loss.item())
            if log_steps and len(losses) >= log_steps: break
        torch.cuda.synchronize(); ep_times.append(time.perf_counter() - t0)
        if log_steps and len(losses) >= log_steps: break
        v = evaluate(va)["acc"]
        if v > best: best, bad, best_state = v, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience: break
    peak = torch.cuda.max_memory_allocated() / 2**20
    if log_steps: res = dict(losses=losses)
    else:
        model.load_state_dict(best_state); res = evaluate(te)
    res.update(peak_MB=round(peak), epoch_s=round(statistics.median(ep_times), 1)); del model, opt; free()
    return res

if RUN_EXP7:
    X, meta = build_sweep_images()
    rows = []
    for fold, tr, va, te in lopo_folds(meta):
        for name, mode, native in [("SSCNN (strips, native)", "strips", True), ("Conventional (frozen BN)", "conv", False),
                                   ("Checkpointing", "ckpt", False)]:
            r = train_eval(X, meta, tr, va, te, mode, native)
            rows.append(dict(fold=fold, model=name, n_test=len(te), **{k: v for k, v in r.items()}))
            print(rows[-1])
    df = save("exp7_sweep_images_lopo", rows)
    print(df.groupby("model")[["acc", "sens", "spec", "peak_MB", "epoch_s"]].agg(["mean", "std"]))

# %% [EXP 3] training-curve equivalence: same seed, same data order, deterministic kernels
if RUN_EXP3:
    X = np.load(f"{OUT}/sweep_images.npy", mmap_mode="r"); meta = pd.read_csv(f"{OUT}/sweep_meta.csv")
    fold, tr, va, te = next(lopo_folds(meta))
    torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.benchmark = False
    curves = {}
    with torch.backends.cudnn.flags(enabled=False):          # same (native) convolution backend for both runs
        for name, mode in [("conventional", "conv"), ("strips", "strips")]:
            curves[name] = train_eval(X, meta, tr, va, te, mode, native=True, log_steps=300, seed=0)["losses"]
    torch.use_deterministic_algorithms(False)
    n = min(map(len, curves.values()))
    df = pd.DataFrame({"step": range(1, n + 1), "conventional": curves["conventional"][:n], "strips": curves["strips"][:n]})
    df["abs_diff"] = (df.conventional - df.strips).abs(); df.to_csv(f"{OUT}/exp3_training_curves.csv", index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(df.step, df.conventional, label="Conventional", lw=1.2); ax.plot(df.step, df.strips, "--", label="Strip streaming", lw=1.2)
    ax.set_xlabel("Training step"); ax.set_ylabel("Training loss"); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(f"{OUT}/exp3_training_curves.png", dpi=300)
    print("max |loss difference| over", n, "steps:", df.abs_diff.max())

print(f"\nAll requested experiments finished. Results are in {OUT} (Google Drive: MyDrive/sscnn_results).")
