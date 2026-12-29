"""Do the LayerNorm and compiled-conv faults reach whole models used the normal way? Gradients on the device vs float64 CPU."""
import copy, sys, warnings
import torch, torch.nn as nn, torch.nn.functional as F
warnings.filterwarnings("ignore")
dev = sys.argv[1] if len(sys.argv) > 1 else "mps"


class GPT(nn.Module):
    def __init__(s, frozen=False):
        super().__init__()
        s.tok, s.pos = nn.Embedding(100, 64), nn.Embedding(32, 64)
        s.blocks = nn.ModuleList(nn.TransformerEncoderLayer(64, 4, 128, 0.0, batch_first=True, norm_first=True) for _ in range(2))
        s.norm, s.head = nn.LayerNorm(64), nn.Linear(64, 100)
        if frozen:
            for m in (s.tok, s.pos, s.blocks):
                m.requires_grad_(False)

    def forward(s, i):
        x = s.tok(i) + s.pos(torch.arange(i.shape[1], device=i.device))
        for b in s.blocks:
            x = b(x)
        return s.head(s.norm(x)).flatten(0, 1)


def cnn():
    return nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))


def grads(m, x, y, d, dtype, comp=False):
    m = copy.deepcopy(m).to(d, dtype)
    x, y = x.to(d, dtype) if x.is_floating_point() else x.to(d), y.to(d)
    loss = F.cross_entropy((torch.compile(m) if comp else m)(x), y)
    loss.backward()
    return loss.item(), {n: p.grad.detach().cpu().double() for n, p in m.named_parameters() if p.grad is not None}


torch.manual_seed(0)
ids, tgt = torch.randint(100, (16, 32)), torch.randint(100, (512,))
img, lab, tab = torch.randn(32, 3, 32, 32), torch.randint(10, (32,)), torch.randn(256, 20)
cases = {
    "GPT trained from scratch": (GPT(), ids, tgt, False),
    "GPT, frozen body, new norm + head": (GPT(True), ids, tgt, False),
    "MLP that starts with LayerNorm (tabular)": (nn.Sequential(nn.LayerNorm(20), nn.Linear(20, 64), nn.GELU(), nn.LayerNorm(64), nn.Linear(64, 10)), tab, torch.randint(10, (256,)), False),
    "CNN, normal": (cnn(), img, lab, False),
    "CNN, torch.compile": (cnn(), img, lab, True),
}
print("torch", torch.__version__)
for name, (m, x, y, comp) in cases.items():
    l0, g0 = grads(m, x, y, "cpu", torch.float64)
    try:
        l1, g1 = grads(m, x, y, dev, torch.float32, comp)
    except Exception as e:
        print(f"{name:42s} ERROR {type(e).__name__}"); continue
    tot = torch.stack([g.norm() for g in g0.values()]).norm()
    err = {n: ((g1[n] - g0[n]).norm() / g0[n].norm().clamp_min(1e-3 * tot)).item() for n in g0}
    bad = [n for n, e in err.items() if not e <= 1e-3]
    print(f"{name:42s} loss error {abs(l1 - l0) / l0:.0e}  wrong gradients {len(bad)}/{len(err)}  {[(n, float('%.2g' % err[n])) for n in bad]}")
