# PART 2 (v3) - paste into a NEW cell BELOW the main script cell and run it.
# 1) downloads the EARNDB stimulus-marker files (extension .trig) in parallel
# 2) builds sweep images from the ABR channel (units nV), max 100 images per listener, records in random order
import os, glob, random, collections, urllib.request, concurrent.futures
import numpy as np, pandas as pd, wfdb
from scipy.signal import butter, sosfiltfilt

MAX_IMAGES_PER_LISTENER = 100
for db in ["earndb", "earh"]:
    if not glob.glob(f"{DATA_DIR}/{db}/**/*.hea", recursive=True):
        os.makedirs(f"{DATA_DIR}/{db}", exist_ok=True); wfdb.dl_database(db, f"{DATA_DIR}/{db}")

# ---- 1) download .trig files for EARNDB ----
URL = "https://physionet.org/files/earndb/1.0.0/"
root = f"{DATA_DIR}/earndb"
raw = [h for h in glob.glob(f"{root}/**/*.hea", recursive=True) if "_raw" in os.path.basename(h)]
def fetch(h):
    base = h[:-4]; dest = base + ".trig"
    if os.path.exists(dest): return True
    try:
        urllib.request.urlretrieve(URL + os.path.relpath(base, root).replace(os.sep, "/") + ".trig", dest); return True
    except Exception:
        return False
with concurrent.futures.ThreadPoolExecutor(16) as ex:
    got = list(ex.map(fetch, raw))
print(f"EARNDB marker files (.trig): {sum(got)} of {len(raw)} available")

# ---- 2) build images ----
def abr_channel(rec):
    units = [str(u).strip().lower() for u in rec.units]
    if "nv" in units: return units.index("nv")
    for i, n in enumerate(str(s).lower() for s in rec.sig_name):
        if "abr" in n or "eeg" in n: return i
    return None

def onsets(base, rec):
    for ext in ["trig", "trg"] + sorted({os.path.splitext(f)[1][1:] for f in glob.glob(base + ".*")} - {"dat", "hea", "mat", "trig", "trg"}):
        if not os.path.exists(f"{base}.{ext}"): continue
        try:
            ann = wfdb.rdann(base, ext); s = np.asarray(ann.sample); sym = np.asarray(ann.symbol)
            if (sym == "T").sum() > 10: s = s[sym == "T"]
            if len(s) > 10: return np.sort(s), f"{ext} file"
        except Exception:
            pass
    for i, n in enumerate(str(s).lower() for s in rec.sig_name):
        if any(k in n for k in ("trig", "stim", "marker", "event")):
            t = rec.p_signal[:, i]; thr = (np.nanmax(t) + np.nanmin(t)) / 2
            return np.flatnonzero((t[1:] > thr) & (t[:-1] <= thr)) + 1, f"channel '{rec.sig_name[i]}'"
    return None, None

imgs, meta, report, per_listener = [], [], collections.Counter(), collections.Counter()
rng = random.Random(0)
for db, label in [("earndb", 0), ("earh", 1)]:
    heas = [h for h in glob.glob(f"{DATA_DIR}/{db}/**/*.hea", recursive=True)
            if "_ave" not in os.path.basename(h) and "/average/" not in h.replace(os.sep, "/").lower()]
    rng.shuffle(heas)                                  # random order -> the cap samples all conditions
    print(f"{db}: {len(heas)} raw records")
    for hea in heas:
        base = hea[:-4]; subj = subject_of(base, db)
        if per_listener[subj] >= MAX_IMAGES_PER_LISTENER: continue
        try:
            rec = wfdb.rdrecord(base)
        except Exception:
            report[(db, "unreadable")] += 1; continue
        ch = abr_channel(rec)
        if ch is None: report[(db, "no ABR channel (OAE only)")] += 1; continue
        on, how = onsets(base, rec)
        if on is None or len(on) < SWEEPS_PER_IMAGE: report[(db, "no/too few stimulus markers")] += 1; continue
        sig = np.nan_to_num(rec.p_signal[:, ch].astype(np.float64)); fs = rec.fs
        if fs > 6000: sig = sosfiltfilt(butter(2, [100, 3000], btype="band", fs=fs, output="sos"), sig)
        L = int(np.median(np.diff(on))) * EPOCH_PERIODS
        on = on[on + L <= len(sig)]
        if len(on) < SWEEPS_PER_IMAGE: report[(db, "too few complete sweeps")] += 1; continue
        ep = np.stack([sig[o:o + L] for o in on]); pk = np.abs(ep).max(1); ep = ep[pk <= 3 * np.median(pk)]
        x_old = np.linspace(0, 1, L); x_new = np.linspace(0, 1, IMAGE_WIDTH); n_img = 0
        for k in range(len(ep) // SWEEPS_PER_IMAGE):
            if per_listener[subj] >= MAX_IMAGES_PER_LISTENER: break
            block = ep[k * SWEEPS_PER_IMAGE:(k + 1) * SWEEPS_PER_IMAGE]
            img = np.stack([np.interp(x_new, x_old, r) for r in block]); img = (img - img.mean()) / (img.std() + 1e-12)
            imgs.append(img.astype(np.float16)); per_listener[subj] += 1; n_img += 1
            meta.append(dict(record=os.path.basename(base), db=db, label=label, subject=subj, block=k))
        report[(db, f"used: onsets from {how}, channel '{rec.sig_name[ch]}' ({rec.units[ch]})")] += 1

print("\nWhat was used / skipped:")
for (db, what), n in sorted(report.items()): print(f"  {db:7s} {n:5d}  {what}")
X = np.stack(imgs); del imgs
meta = pd.DataFrame(meta)
np.save(f"{OUT}/sweep_images.npy", X); meta.to_csv(f"{OUT}/sweep_meta.csv", index=False)
print("\nimages:", X.shape, "| per database:", meta.groupby("db").size().to_dict(),
      "| subjects:", meta.groupby("db")["subject"].nunique().to_dict())
print(meta.groupby(["db", "subject"]).size())
