# PART 1 - FP16 control (paste into a NEW cell BELOW the main script cell; run after the main cell has finished).
# Measures, in the SAME session:
#   strips_vs_conv_rel_grad      : strip streaming vs conventional (repeats Experiment 2a)
#   conv_cudnn_vs_native_rel_grad: conventional vs conventional with two backends (control = normal FP16 noise)
rows = []
for arch in ["resnet18", "resnet50", "densenet121"]:
    for (H, W) in [(256, 512), (251, 509)]:
        torch.manual_seed(0); model = build(arch).to(DEV).train()
        x = torch.randn(2, 1, H, W, device=DEV); w = torch.randn(2, 2, device=DEV)
        ps = [p for p in model.parameters() if p.requires_grad]
        def grads(mode, native):
            set_mode(model, mode, native=native, h=64); [setattr(p, "grad", None) for p in ps]
            with torch.backends.cudnn.flags(enabled=not native), torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            (out.float() * w).sum().backward()
            return torch.cat([p.grad.reshape(-1).float() for p in ps])
        g_conv_cudnn = grads("conv", False)
        g_conv_native = grads("conv", True)
        g_strips_native = grads("strips", True)
        rows.append(dict(arch=arch, input=f"{H}x{W}",
                         strips_vs_conv_rel_grad=rel(g_conv_native, g_strips_native),
                         conv_cudnn_vs_native_rel_grad=rel(g_conv_cudnn, g_conv_native)))
        del model; free()
save("exp2c_fp16_control", rows)
print(torch.__version__, torch.backends.cudnn.version(), torch.cuda.get_device_name(0))
