# =============================================================================
# PART 5 - Overlap of strip streaming vs the tile overlap of streaming CNNs [31] (Reviewer 1, comment 5)
# Run AFTER the main cell (0_main_sscnn.py with every RUN_* switch = False), in the same Colab session.
# Paste this WHOLE file into ONE new cell and run it. Takes a few minutes.
#
# For the streamed groups of ResNet-18, ResNet-50 and DenseNet-121 it reports
#   (a) the analytic overlap o_G of Eq. (3) (what our strips use),
#   (b) the overlap found with the probing procedure of Pinckaers et al. [31] (Algorithm 2 there):
#       every convolution kernel is replaced by a uniform averaging kernel, batch normalisation by identity,
#       an all-ones tile is passed forward and a gradient of ones backward, and the border rows whose
#       activations (forward) or input gradients (backward) are not at the maximum value are counted,
#   (c) the smallest overlap that keeps strip execution exact in FP64 (found by lowering the overlap
#       until outputs or gradients differ from conventional execution) - this shows whether o_G is minimal.
# =============================================================================
import copy
import pandas as pd, torch, torch.nn as nn

def probe_31(group, S, T=256):
    """Pinckaers et al. [31]-style probe on a T x T all-ones tile. Returns invalid border rows (top edge)."""
    g = copy.deepcopy(group).double().cpu().eval()
    for name, m in list(g.named_modules()):
        if isinstance(m, (nn.Conv2d,)):
            n = m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
            with torch.no_grad():
                m.weight.fill_(1.0 / n)
                if m.bias is not None: m.bias.zero_()
    for parent in g.modules():                                    # batch normalisation -> identity
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.modules.batchnorm._BatchNorm): setattr(parent, cname, nn.Identity())
    x = torch.ones(1, 1, T, T, dtype=torch.float64, requires_grad=True)
    y = g(x)
    def invalid_rows(t):                                         # rows from the top edge that are below the maximum
        c = t.shape[-1] // 2
        col = t[..., c - 2:c + 3].amin(dim=(0, 1, 3))             # central columns only (away from left/right edges)
        mx = col.max(); k = 0
        while k < len(col) and col[k] < mx * (1 - 1e-9): k += 1
        return k
    f_out = invalid_rows(y.detach())
    y.backward(torch.ones_like(y))
    b_in = invalid_rows(x.grad)
    return dict(forward_invalid_output_rows=f_out, forward_invalid_input_px=f_out * S, backward_invalid_input_px=b_in)

def minimal_exact_overlap(arch, H=256, W=512, h=64):
    """Lower the overlap below o_G until FP64 strip execution is no longer exact."""
    torch.manual_seed(0)
    model = build(arch).to(DEV, dtype=torch.float64).train()
    x = torch.randn(1, 1, H, W, device=DEV, dtype=torch.float64)
    wts = torch.randn(1, 2, device=DEV, dtype=torch.float64)
    params = [p for p in model.parameters() if p.requires_grad]
    def run(mode):
        set_mode(model, mode, native=True, h=h)
        for p in params: p.grad = None
        out = model(x); (out * wts).sum().backward()
        return out.detach(), torch.cat([p.grad.reshape(-1) for p in params])
    o_ref, g_ref = run("conv"); oG = model.geom["o"]; rows = []
    for o_try in range(oG, -1, -1):
        model.geom = dict(model.geom, o=o_try)
        o, gr = run("strips"); eo, eg = rel(o_ref, o), rel(g_ref, gr)
        rows.append(dict(overlap=o_try, out_err=eo, grad_err=eg, exact=(eo < 1e-12 and eg < 1e-10)))
        if not rows[-1]["exact"]: break
    model.geom = dict(model.geom, o=oG)
    exact = [r["overlap"] for r in rows if r["exact"]]
    del model; free()
    return min(exact) if exact else None, rows

out = []
for arch in ["resnet18", "resnet50", "densenet121"]:
    m = build(arch); geo = m.geom
    p = probe_31(m.group, geo["S"])
    mn, trace = minimal_exact_overlap(arch)
    out.append(dict(arch=arch, S_G=geo["S"], analytic_o_G=geo["o"], receptive_field_rows=geo["o"] + 1,
                    smallest_exact_overlap=mn, **p))
    print(arch, "| exactness while lowering the overlap:",
          [(r["overlap"], f"{r['out_err']:.1e}", f"{r['grad_err']:.1e}") for r in trace[-3:]])
save("exp10_overlap_comparison", out)
print("Send me exp10_overlap_comparison.csv (or a screenshot of the table above).")
