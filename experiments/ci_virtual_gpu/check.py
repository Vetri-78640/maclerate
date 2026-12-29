import platform, subprocess, torch, torch.nn as nn, torch.nn.functional as F
sh = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout.strip()
name = getattr(torch.backends.mps, "get_name", lambda: "?")
print("ENV torch", torch.__version__, "macos", platform.mac_ver()[0], sh("sysctl", "-n", "machdep.cpu.brand_string"), "| mps", torch.backends.mps.is_available(), end=" ")
if not torch.backends.mps.is_available(): print(); raise SystemExit
try: print("|", name())
except Exception: print()
torch.manual_seed(0); d = "mps"
def err(f, *t):
    c = f(*t); g = f(*[x.to(d) for x in t]).cpu(); return "%.3g" % ((g - c).norm() / (c.norm() + 1e-12)).item()
x, w, b = torch.randn(64, 16), torch.randn(32, 16), torch.randn(32)
print("OPS linear+bias", err(F.linear, x, w, b), "| linear nobias", err(F.linear, x, w), "| matmul", err(lambda x, w: x @ w.T, x, w), "| matmul+b", err(lambda x, w, b: x @ w.T + b, x, w, b), "| addmm", err(lambda x, w, b: torch.addmm(b, x, w.T), x, w, b), "| add", err(lambda x: x + x, x), "| 3d linear+bias", err(F.linear, x.view(4, 16, 16), w, b))
g = F.linear(x.to(d), w.to(d), b.to(d)).cpu(); base = x @ w.T; imp = (g - base)
print("BIAS used by gpu vs true: ratio per output", [round(v, 3) for v in (imp.mean(0) / b)[:8].tolist()], "spread over rows %.2g" % imp.std(0).max().item())
print("BIAS applied (first 8)", [round(v, 3) for v in imp.mean(0)[:8].tolist()], "true", [round(v, 3) for v in b[:8].tolist()])
for o in (1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 256): 
    W_, B_ = torch.randn(o, 16), torch.randn(o); print("OUT%d" % o, err(F.linear, x, W_, B_), end=" ")
print()
def gerr(f, shape, *ps):
    out = []
    for dev in ("cpu", d):
        q = [p.to(dev).detach().requires_grad_() for p in ps]; torch.manual_seed(0); f(torch.ones(shape).to(dev) * 0.5 + 0, *q).pow(2).sum().backward(); out.append([p.grad.cpu() for p in q])
    return ["%.2g" % ((a - c).norm() / (c.norm() + 1e-12)).item() for a, c in zip(out[1], out[0])]
print("GRAD linear", gerr(F.linear, (8, 16), w, b))
k = torch.randn(8, 3, 3, 3); kb = torch.randn(8); im = torch.randn(4, 3, 16, 16)
print("OTHER conv2d+bias", err(F.conv2d, im, k, kb), "| layernorm", err(lambda x, a, c: F.layer_norm(x, (16,), a, c), x, torch.randn(16), torch.randn(16)), "| batchnorm", err(lambda x: F.batch_norm(x, None, None, training=True), im), "| sdpa", err(lambda q: F.scaled_dot_product_attention(q, q, q), torch.randn(2, 4, 8, 16)), "| gelu", err(F.gelu, x), "| softmax", err(lambda x: x.softmax(-1), x), "| embedding", err(lambda t: F.embedding(torch.arange(9, device=t.device), t), w))
