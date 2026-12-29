"""Published silent MPS bugs as small checks. The key is the issue number in github.com/pytorch/pytorch/issues.

Each check rebuilds the situation the issue describes and returns {"wrong": bool, "error": relative error}. The cases were
found by the people who filed the issues; only the checks were written here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def r(*shape):
    return torch.randn(*shape)


def rel(cpu, mps):
    pairs = [(c.detach().double(), m.detach().cpu().double()) for c, m in zip(cpu, mps)]
    e = max(((m - c).norm() / c.norm().clamp_min(1e-12)).item() for c, m in pairs)
    return {"wrong": not e <= 1e-3, "rel_err": e}


def both(fn, *tensors):
    """fn(*tensors) -> tensors, on the CPU and on the GPU."""
    torch.manual_seed(0)
    return rel(fn(*tensors), fn(*[t.to("mps") for t in tensors]))


def grads(fn, *tensors):
    """Gradients of fn(*tensors) -> scalar with respect to every tensor."""
    def run(*ts):
        ts = [t.detach().clone().requires_grad_() for t in ts]
        fn(*ts).backward()
        return [t.grad for t in ts]
    return both(run, *tensors)


def compiled(fn, *tensors):
    """Compiled against normal, both on the GPU."""
    getattr(torch, "compiler", torch._dynamo).reset()
    ts = [t.to("mps") for t in tensors]
    return rel([fn(*ts).cpu()], [torch.compile(fn)(*ts)])


def addcdiv_noncontiguous():
    def f(x, y, z):
        a, b = x.t().clone(memory_format=torch.preserve_format), x.t().contiguous()
        return a.addcdiv_(y.t(), z.t().abs() + 1, value=0.5), b.t()
    return both(f, r(4, 6), r(4, 6), r(4, 6))


def optimizer_noncontiguous():
    """The effect of 118115 on training: a weight stored transposed must still be updated by AdamW."""
    def f(w0, x):
        w = nn.Parameter(w0.t())
        opt = torch.optim.AdamW([w], lr=0.1, foreach=False)
        for _ in range(3):
            opt.zero_grad()
            (x @ w).pow(2).mean().backward()
            opt.step()
        return [w - w0.t()]
    return both(f, r(8, 16), r(32, 16))


def activation_sum_1d():
    res = [grads(lambda x, f=f: f(x).sum(), r(16)) for f in (F.leaky_relu, F.gelu, F.mish)]
    return max(res, key=lambda d: d["rel_err"])


def layernorm_backward():
    def f(x, w, b):
        w, b = w.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
        (F.layer_norm(x, (4,), w, b) * torch.arange(1.0, 5, device=x.device)).sum().backward()
        return w.grad, b.grad
    return both(f, r(2, 4), torch.ones(4), torch.zeros(4))


def noncontiguous_sdpa():
    def f(q, k, v):
        return [F.scaled_dot_product_attention(*(t.permute(0, 2, 1, 3) for t in (q, k, v)))]
    return both(f, r(84, 3, 3, 64), r(84, 3, 3, 64), r(84, 3, 3, 64))


def causal_mask_half():
    q, k, v = (r(1, 4, 64, 64).to("mps", torch.float16) for _ in range(3))
    mask = torch.ones(64, 64, dtype=torch.bool, device="mps").tril()
    e = rel([F.scaled_dot_product_attention(q, k, v, attn_mask=mask).cpu()], [F.scaled_dot_product_attention(q, k, v, is_causal=True)])
    return {"wrong": not e["rel_err"] <= 0.05, "rel_err": e["rel_err"]}


def lstm_dropout():
    torch.manual_seed(0)
    lstm, x = nn.LSTM(4, 4, 2, dropout=0.5).to("mps"), r(3, 2, 4).to("mps").requires_grad_()

    def loss(z):
        torch.mps.manual_seed(42)
        return lstm(z)[0].sum()
    loss(x).backward()
    d, h = r(3, 2, 4).to("mps"), 1e-2
    with torch.no_grad():
        numeric = ((loss(x + h * d) - loss(x - h * d)) / (2 * h)).item()
    e = abs((x.grad * d).sum().item() - numeric) / max(abs(numeric), 1e-3)
    return {"wrong": e > 0.05, "rel_err": e}


def lstm_after_lstm():
    def run(dev):
        for bi in (False, True):
            torch.manual_seed(0)
            m, x = nn.LSTM(32, 64, batch_first=True, bidirectional=bi).to(dev), r(64, 50, 32).to(dev)
            m(x)[0].pow(2).mean().backward()
        return [p.grad for p in m.parameters()]
    return rel(run("cpu"), run("mps"))


def lstm_eval_dropout():
    torch.manual_seed(0)
    m, x = nn.LSTM(4, 8, 2, dropout=0.5).to("mps"), r(5, 2, 4).to("mps")
    m.train()(x)
    a = m.eval()(x)[0]
    return rel([m.cpu()(x.cpu())[0]], [a])


def index_add_after_mean():
    return compiled(lambda x: torch.zeros(1, device=x.device).index_add(0, torch.zeros(1, dtype=torch.long, device=x.device), x.mean(-1)), torch.ones(1, 64))


def scatter_add_offset():
    def f(x):
        out = torch.zeros(10, device=x.device)
        out[2:].scatter_add_(0, torch.arange(8, device=x.device).flip(0), x[2:])
        return [out]
    return both(f, r(10))


def bag_scale_grad():
    def f(w):
        w = w.detach().clone().requires_grad_()
        F.embedding_bag(torch.tensor([1, 1], device=w.device), w, torch.tensor([0], device=w.device), mode="sum", scale_grad_by_freq=True).sum().backward()
        return [w.grad]
    return both(f, r(4, 3))


PUBLISHED = {
    "118115_addcdiv_noncontiguous": addcdiv_noncontiguous,
    "118115_adamw_noncontiguous_weight": optimizer_noncontiguous,
    "123178_activation_then_sum_1d": activation_sum_1d,
    "131750_layernorm_on_slice": lambda: both(lambda x: [F.layer_norm(x[:, 1:5], (4,))], r(8, 9)),
    "134580_batchnorm_channels_last": lambda: both(lambda x: [F.batch_norm(x.to(memory_format=torch.channels_last), None, None, training=True)], r(4, 3, 8, 8)),
    "161640_linear_noncontiguous": lambda: both(lambda x, w: [F.linear(x[:, ::2], w[:, ::2])], r(8, 32), r(16, 32)),
    "162730_linear_permuted_weight": lambda: both(lambda x, w, b: [F.linear(x, w.permute(2, 0, 1).reshape(48, -1).t().unflatten(0, (4, 8)).permute(2, 0, 1).flatten(1), b)], r(1, 3, 32), r(4, 8, 48), r(48)),
    "170360_compile_broadcast_sum": lambda: compiled(lambda a, b: (a[:, None] - b[None, :]).sum(), r(32), r(64)),
    "175188_tanh_grad_permuted": lambda: grads(lambda x: torch.tanh(x.permute(0, 3, 1, 2)).sum() + torch.sigmoid(x.permute(0, 3, 1, 2)).sum(), r(1, 7, 4, 3)),
    "175189_batchnorm_grad_channels_last": lambda: grads(lambda x, w, b: (F.batch_norm(x.to(memory_format=torch.channels_last), None, None, w, b, training=True) * torch.linspace(0, 1, 64, device=x.device).view(8, 8)).sum(), r(4, 3, 8, 8), torch.ones(3), torch.zeros(3)),
    "180744_lstm_dropout_in_eval": lstm_eval_dropout,
    "180776_linear_repeated_3d": lambda: both(lambda x, w: [F.linear(x, w), F.linear(x[:1], w), F.linear(x, w)], r(4, 5, 16), r(32, 16)),
    "181133_attention_noncontiguous": noncontiguous_sdpa,
    "183825_layernorm_backward": layernorm_backward,
    "188335_grouped_conv_tall": lambda: both(lambda x, w: [F.conv2d(x, w, groups=8)], torch.rand(2, 8, 256, 101), r(16, 1, 256, 1)),
    "188438_linear_bias_dropped": lambda: both(lambda x, w, b: [F.linear(x, w, b)], r(80, 1, 2), r(192, 2), r(192)),
    "190056_lstm_dropout_backward": lstm_dropout,
    "190061_embedding_bag_scale_grad": bag_scale_grad,
    "163327_scatter_add_offset": scatter_add_offset,
    "195910_causal_mask_fp16": causal_mask_half,
    "196949_reflection_pad1d_backward": lambda: grads(lambda x: (F.pad(x, (3, 3), mode="reflect") * torch.linspace(0, 1, 70006, device=x.device)).sum(), r(1, 1, 70000)),
    "197114_conv3d_contiguous": lambda: both(lambda x, w: [F.conv3d(x, w, padding=1)], r(1, 32, 8, 8, 8), r(32, 32, 3, 3, 3)),
    "201455_compile_index_add": index_add_after_mean,
    "201764_interpolate_linear": lambda: both(lambda x: [F.interpolate(x, size=29, mode="linear")], torch.arange(9.0).view(1, 1, 9)),
    "204359_lstm_after_lstm": lstm_after_lstm,
    "206819_conv1d_long": lambda: both(lambda x, w: [F.conv1d(x, w)], torch.arange(2.0 * 65536).view(1, 2, 65536), torch.tensor([[[0.0], [1.0]]])),
}
