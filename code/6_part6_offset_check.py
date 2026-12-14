# =============================================================================
# PART 6 - Check of the 321 MB offset correction (Reviewer 2, comment 3)
# Run AFTER the main cell (0_main_sscnn.py with every RUN_* switch = False). About 10-15 minutes.
#
# Supplementary Note 2: in the second benchmark run a 321 MB tensor stayed allocated and was subtracted.
# This experiment reproduces that situation on purpose. Every configuration is measured twice:
#   clean  - nothing else on the GPU (as in the first run)
#   raw    - with a 321 MB tensor left allocated (as in the second run)
# and corrected = raw - offset (offset = memory allocated before the measurement).
# If corrected equals clean, the correction used in the paper is valid.
# =============================================================================
import torch, pandas as pd

CONFIGS = []
for arch in ["resnet18", "resnet50", "densenet121"]:
    for B in [8, 16, 32]:
        for mode, native in [("conv", False), ("ckpt", False), ("tiles", True), ("strips", True), ("strips", False)]:
            CONFIGS.append((arch, mode, native, B))

rows = []
for arch, mode, native, B in CONFIGS:
    clean = bench_rep(arch, mode, B, 256, 512, native=native, repeats=2)
    resid = torch.empty(321 * 2**20, dtype=torch.uint8, device=DEV)          # the left-over 321 MB tensor
    torch.cuda.synchronize(); offset = torch.cuda.memory_allocated() / 2**20
    raw = bench_rep(arch, mode, B, 256, 512, native=native, repeats=2)
    del resid; free()
    if clean["status"] != "ok" or raw["status"] != "ok":
        rows.append(dict(arch=arch, strategy=mode, backend=clean["backend"], B=B, status="OOM")); continue
    corr = raw["alloc_MB"] - offset
    rows.append(dict(arch=arch, strategy=mode, backend=clean["backend"], B=B,
                     clean_alloc_MB=clean["alloc_MB"], raw_alloc_MB=raw["alloc_MB"], offset_MB=round(offset, 1),
                     corrected_alloc_MB=round(corr), corrected_minus_clean_MB=round(corr - clean["alloc_MB"], 1),
                     clean_step_ms=clean["step_ms"], raw_step_ms=raw["step_ms"]))
    print(rows[-1])
df = save("exp11_offset_check", rows)
ok = df.dropna(subset=["corrected_minus_clean_MB"])
print(f"\n{len(ok)} configurations: corrected - clean = {ok.corrected_minus_clean_MB.min()} to "
      f"{ok.corrected_minus_clean_MB.max()} MB (median {ok.corrected_minus_clean_MB.median()} MB)")
print("Send me exp11_offset_check.csv")
