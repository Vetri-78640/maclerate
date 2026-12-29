"""Which training steps does this torch version compute wrongly on an Apple GPU, without an error?

Part 1 runs common training patterns in four modes and compares the output and every gradient with float64 on the CPU.
Part 2 re-runs bugs that were published in PyTorch's issue tracker, each named by its issue number.
Needs only torch. Run through run.sh, which restarts after a crash: python sweep.py results.jsonl
"""
import contextlib
import copy
import ctypes
import json
import math
import os
import platform
import sys
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
MODES = {"fp32": (None, False), "compile": (None, True), "fp16": (torch.float16, False), "bf16": (torch.bfloat16, False)}


class Fn(nn.Module):
    """A function of named parameters and inputs, as a module, so it can be compiled and moved."""

    def __init__(self, fn, **params):
        super().__init__()
        self.fn = fn
        for k, v in params.items():
            setattr(self, k, nn.Parameter(v))

    def forward(self, *x):
        return self.fn(self, *x)


def r(*shape):
    return torch.randn(*shape)


class Block(nn.Module):
    def __init__(self, d, h, norm=nn.LayerNorm, mlp="gelu", causal=True, fused=True):
        super().__init__()
        self.h, self.causal, self.fused, self.mlp = h, causal, fused, mlp
        self.n1, self.n2, self.qkv, self.o = norm(d), norm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.a, self.b = nn.Linear(d, 4 * d if mlp == "gelu" else 8 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = (z.view(n, t, self.h, -1).transpose(1, 2) for z in self.qkv(self.n1(x)).chunk(3, -1))
        if self.fused:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        else:
            s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
            if self.causal:
                s = s.masked_fill(~torch.ones(t, t, dtype=torch.bool, device=x.device).tril(), float("-inf"))
            y = s.softmax(-1) @ v
        x = x + self.o(y.transpose(1, 2).reshape(n, t, d))
        z = self.a(self.n2(x))
        z = F.gelu(z) if self.mlp == "gelu" else F.silu(z.chunk(2, -1)[0]) * z.chunk(2, -1)[1]
        return x + self.b(z)


class First(nn.Module):
    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, x):
        return self.rnn(x)[0]


class GPT(nn.Module):
    def __init__(self, d, tied):
        super().__init__()
        self.e, self.p, self.b, self.o = nn.Embedding(97, d), nn.Parameter(r(32, d) * 0.02), Block(d, 4), nn.Linear(d, 97, bias=False)
        if tied:
            self.o.weight = self.e.weight

    def forward(self, t):
        return self.o(self.b(self.e(t) + self.p[: t.shape[1]]))


def seq(*m):
    return nn.Sequential(*m)


def tokens(n, t):
    return torch.randint(0, 97, (n, t))


# name -> function of size (0 small, 1 large) returning (module, inputs)
PATTERNS = {
    "linear": lambda s: (nn.Linear(16, 32), [r([8, 512][s], 16)]),
    "linear_3d": lambda s: (nn.Linear(64, 128), [r([2, 64][s], 32, 64)]),
    "linear_transposed_input": lambda s: (Fn(lambda m, x: F.linear(x.transpose(0, 1), m.w, m.b), w=r(32, 16), b=r(32)), [r(16, [8, 512][s])]),
    "linear_transposed_weight": lambda s: (Fn(lambda m, x: F.linear(x, m.w.t(), m.b), w=r(16, 32), b=r(32)), [r([8, 512][s], 16)]),
    "mlp_batchnorm1d": lambda s: (seq(nn.Linear(16, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 4)), [r([16, 2048][s], 16)]),
    "conv1d": lambda s: (seq(nn.Conv1d(4, 16, 5, padding=2), nn.ReLU(), nn.Conv1d(16, 8, 3)), [r(4, 4, [32, 2048][s])]),
    "conv2d": lambda s: (seq(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 8, 3)), [r([2, 32][s], 3, 16, 16)]),
    "conv2d_strided_dilated": lambda s: (seq(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.Conv2d(16, 8, 3, dilation=2)), [r([2, 32][s], 3, 24, 24)]),
    "conv2d_depthwise": lambda s: (seq(nn.Conv2d(16, 16, 7, padding=3, groups=16), nn.GELU(), nn.Conv2d(16, 8, 1)), [r([2, 32][s], 16, 16, 16)]),
    "conv2d_channels_last": lambda s: (Fn(lambda m, x: F.conv2d(x.contiguous(memory_format=torch.channels_last), m.w, m.b, padding=1), w=r(8, 3, 3, 3), b=r(8)), [r([2, 32][s], 3, 16, 16)]),
    "conv3d": lambda s: (nn.Conv3d(2, 4, 3, padding=1), [r([1, 8][s], 2, 8, 12, 12)]),
    "conv_transpose2d": lambda s: (seq(nn.ConvTranspose2d(8, 8, 4, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 3, 3)), [r([2, 32][s], 8, 8, 8)]),
    "conv_batchnorm": lambda s: (seq(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(), nn.Conv2d(16, 4, 3)), [r([4, 32][s], 3, 16, 16)]),
    "batchnorm2d_channels_last": lambda s: (seq(Fn(lambda m, x: x.contiguous(memory_format=torch.channels_last)), nn.BatchNorm2d(4)), [r([4, 32][s], 4, 16, 16)]),
    "conv_groupnorm": lambda s: (seq(nn.Conv2d(3, 16, 3), nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv2d(16, 4, 3)), [r([2, 32][s], 3, 16, 16)]),
    "instancenorm2d": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.InstanceNorm2d(8, affine=True)), [r([2, 32][s], 3, 16, 16)]),
    "maxpool2d": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.MaxPool2d(2), nn.Conv2d(8, 4, 3)), [r([2, 32][s], 3, 18, 18)]),
    "avgpool2d": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.AvgPool2d(3, 2, 1), nn.Conv2d(8, 4, 3)), [r([2, 32][s], 3, 18, 18)]),
    "adaptive_avgpool2d": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(128, 4)), [r([2, 32][s], 3, 18, 18)]),
    "adaptive_maxpool2d": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.AdaptiveMaxPool2d(4), nn.Flatten(), nn.Linear(128, 4)), [r([2, 32][s], 3, 18, 18)]),
    "upsample_bilinear": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(8, 4, 3)), [r([2, 16][s], 3, 16, 16)]),
    "upsample_nearest": lambda s: (seq(nn.Conv2d(3, 8, 3), nn.Upsample(scale_factor=2), nn.Conv2d(8, 4, 3)), [r([2, 16][s], 3, 16, 16)]),
    "pixel_shuffle": lambda s: (seq(nn.Conv2d(3, 16, 3), nn.PixelShuffle(2), nn.Conv2d(4, 4, 3)), [r([2, 32][s], 3, 16, 16)]),
    "reflection_pad": lambda s: (seq(nn.ReflectionPad2d(2), nn.Conv2d(3, 4, 5)), [r([2, 32][s], 3, 16, 16)]),
    "replication_pad": lambda s: (seq(nn.ReplicationPad2d(2), nn.Conv2d(3, 4, 5)), [r([2, 32][s], 3, 16, 16)]),
    "layernorm": lambda s: (seq(nn.Linear(32, 64), nn.LayerNorm(64), nn.Linear(64, 8)), [r([4, 64][s], 32, 32)]),
    "layernorm_permuted": lambda s: (Fn(lambda m, x: F.layer_norm(x.permute(0, 2, 3, 1), (8,), m.w, m.b).permute(0, 3, 1, 2), w=r(8), b=r(8)), [r([2, 32][s], 8, 16, 16)]),
    "rmsnorm": lambda s: (Fn(lambda m, x: x @ m.w / (x @ m.w).pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * m.g, w=r(32, 64), g=r(64)), [r([4, 64][s], 32, 32)]),
    "embedding_mean": lambda s: (seq(nn.Embedding(97, 32), Fn(lambda m, x: x.mean(1)), nn.Linear(32, 4)), [tokens([4, 256][s], 32)]),
    "embedding_bag": lambda s: (seq(nn.EmbeddingBag(97, 32, mode="mean"), nn.Linear(32, 4)), [tokens([4, 256][s], 32)]),
    "gpt_block_fused": lambda s: (Block(32, 4), [r([2, 16][s], [16, 128][s], 32)]),
    "gpt_block_manual": lambda s: (Block(32, 4, fused=False), [r([2, 16][s], [16, 128][s], 32)]),
    "vit_block": lambda s: (Block(32, 4, causal=False), [r([2, 16][s], [16, 128][s], 32)]),
    "swiglu_block": lambda s: (Block(32, 4, mlp="swiglu"), [r([2, 16][s], [16, 128][s], 32)]),
    "gpt_tied_embedding": lambda s: (GPT(32, True), [tokens([2, 32][s], 32)]),
    "gpt_untied": lambda s: (GPT(32, False), [tokens([2, 32][s], 32)]),
    "encoder_layer": lambda s: (nn.TransformerEncoderLayer(32, 4, 64, 0.0, batch_first=True, norm_first=True), [r([2, 16][s], [16, 128][s], 32)]),
    "attention_bool_mask": lambda s: (Fn(lambda m, x: F.scaled_dot_product_attention((x @ m.q).view(x.shape[0], -1, 4, 8).transpose(1, 2), (x @ m.k).view(x.shape[0], -1, 4, 8).transpose(1, 2), x.view(x.shape[0], -1, 4, 8).transpose(1, 2), attn_mask=(torch.arange(x.shape[1], device=x.device) < x.shape[1] - 3)[None, None, None]), q=r(32, 32), k=r(32, 32)), [r([2, 16][s], [16, 128][s], 32)]),
    "rotary_attention": lambda s: (Fn(lambda m, x: rotary(x @ m.w) @ rotary(x).transpose(-2, -1), w=r(32, 32)), [r([2, 16][s], [16, 128][s], 32)]),
    "lstm": lambda s: (First(nn.LSTM(16, 32, 2, batch_first=True)), [r([2, 32][s], [8, 64][s], 16)]),
    "lstm_bidirectional": lambda s: (First(nn.LSTM(16, 32, 1, batch_first=True, bidirectional=True)), [r([2, 32][s], [8, 64][s], 16)]),
    "gru": lambda s: (First(nn.GRU(16, 32, 1, batch_first=True)), [r([2, 32][s], [8, 64][s], 16)]),
    "cross_entropy_smooth": lambda s: (Fn(lambda m, x, t: F.cross_entropy(x @ m.w, t, label_smoothing=0.1, reduction="none"), w=r(32, 97)), [r([8, 4096][s], 32), torch.randint(0, 97, ([8, 4096][s],))]),
    "cross_entropy_ignore": lambda s: (Fn(lambda m, x, t: F.cross_entropy(x @ m.w, t.masked_fill(t < 20, -100)), w=r(32, 97)), [r([8, 4096][s], 32), torch.randint(0, 97, ([8, 4096][s],))]),
    "bce_logits_posweight": lambda s: (Fn(lambda m, x: F.binary_cross_entropy_with_logits(x @ m.w, (x[:, :4] > 0).to(x.dtype), pos_weight=m.p.detach().exp()), w=r(32, 4), p=r(4)), [r([8, 4096][s], 32)]),
    "huber": lambda s: (Fn(lambda m, x: F.huber_loss(x @ m.w, x[:, :4].detach(), reduction="none"), w=r(32, 4)), [r([8, 4096][s], 32)]),
    "sum_over_batch_and_space": lambda s: (Fn(lambda m, x: (x * m.w[None, :, None, None]).sum((0, 2, 3)), w=r(8)), [r([2, 32][s], 8, 16, 16)]),
    "mean_var": lambda s: (Fn(lambda m, x: (x @ m.w).mean(1) + (x @ m.w).var(1) + (x @ m.w).std(1), w=r(32, 16)), [r([4, 64][s], [32, 512][s], 32)]),
    "norm_normalize": lambda s: (Fn(lambda m, x: F.normalize(x @ m.w, dim=-1) @ F.normalize(m.c, dim=-1).t(), w=r(32, 16), c=r(9, 16)), [r([8, 4096][s], 32)]),
    "logsumexp_logsoftmax": lambda s: (Fn(lambda m, x: (x @ m.w).logsumexp(-1) + (x @ m.w).log_softmax(-1)[..., 0], w=r(32, 16)), [r([8, 4096][s], 32)]),
    "cumsum_cumprod": lambda s: (Fn(lambda m, x: (x * m.w).cumsum(1) + (1 + 0.01 * x * m.w).cumprod(1), w=r(32)), [r([4, 64][s], 32)]),
    "gather_scatter_add": lambda s: (Fn(lambda m, x, i: torch.zeros(x.shape[0], 9, dtype=(x @ m.w).dtype, device=x.device).scatter_add(1, i, (x @ m.w).gather(1, i)), w=r(32, 9)), [r([4, 1024][s], 32), torch.randint(0, 9, ([4, 1024][s], 9))]),
    "index_add_graph": lambda s: (Fn(lambda m, x, i: torch.zeros(9, 16, dtype=(x @ m.w).dtype, device=x.device).index_add(0, i, x @ m.w), w=r(32, 16)), [r([32, 4096][s], 32), torch.randint(0, 9, ([32, 4096][s],))]),
    "topk_sort": lambda s: (Fn(lambda m, x: (x @ m.w).topk(4, -1)[0].sum(-1) + (x @ m.w).sort(-1)[0][..., 2], w=r(32, 16)), [r([8, 1024][s], 32)]),
    "max_amax": lambda s: (Fn(lambda m, x: (x @ m.w).max(-1)[0] + (x @ m.w).amax(-1), w=r(32, 16)), [r([8, 4096][s], 32)]),
    "einsum_bilinear": lambda s: (Fn(lambda m, x: torch.einsum("bi,oij,bj->bo", x, m.w, x), w=r(4, 32, 32)), [r([8, 512][s], 32)]),
    "bmm_transposed": lambda s: (Fn(lambda m, x: torch.bmm((x @ m.w).transpose(1, 2), x), w=r(32, 16)), [r([4, 64][s], [16, 128][s], 32)]),
    "slices_and_cat": lambda s: (Fn(lambda m, x: torch.cat([(x[:, ::2] @ m.w)[1:], (x[:, 1::2] @ m.w)[:-1]], -1), w=r(16, 8)), [r([8, 512][s], 32)]),
    "where_masked_fill": lambda s: (Fn(lambda m, x: torch.where(x > 0, x * m.w, x * m.v).masked_fill(x > 1.5, 0.3), w=r(32), v=r(32)), [r([8, 4096][s], 32)]),
    "activations": lambda s: (Fn(lambda m, x: sum(f(x @ m.w) for f in (F.leaky_relu, F.elu, F.mish, F.softplus, F.hardswish, torch.tanh, torch.sigmoid)), w=r(32, 16)), [r([8, 1024][s], 32)]),
    "activations_permuted": lambda s: (Fn(lambda m, x: sum(f(x.permute(0, 3, 1, 2) * m.w) for f in (F.gelu, F.silu, torch.tanh, torch.sigmoid)), w=r(1)), [r([1, 16][s], 7, 4, 3)]),
    "cdist_rbf": lambda s: (Fn(lambda m, x: torch.exp(-torch.cdist(x, m.c).pow(2) / 32), c=r(9, 16)), [r([8, 1024][s], 16)]),
    "fft_filter": lambda s: (Fn(lambda m, x: torch.fft.irfft(torch.fft.rfft(x) * m.w, n=32), w=r(17)), [r([8, 1024][s], 32)]),
}


def rotary(x):
    t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[:, None] / 10 ** (torch.arange(16, device=x.device, dtype=x.dtype) / 4)
    a, b = x.chunk(2, -1)
    return torch.cat([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1)


def step(model, inputs, input_grad, dtype=None, compiled=False):
    device = inputs[0].device.type
    inputs = [x.detach().requires_grad_(input_grad and x.is_floating_point()) for x in inputs]
    call = torch.compile(model) if compiled else model
    with torch.autocast(device, dtype=dtype) if dtype else contextlib.nullcontext():   # torch 2.4 has no autocast on MPS
        out = call(*inputs)
    g = torch.Generator().manual_seed(1)
    out.backward(torch.randn(out.shape, generator=g).to(out.device, out.dtype))
    res = {"output": out}
    res.update({"grad " + n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    res.update({f"grad input{i}": x.grad for i, x in enumerate(inputs) if x.is_floating_point() and x.grad is not None})
    return {k: v.detach().cpu().double() for k, v in res.items()}


def compare(ref, got):
    if ref.keys() != got.keys():
        return float("inf"), float("inf"), "different set of gradients", None
    total = sum(v.norm().item() ** 2 for k, v in ref.items() if k != "output") ** 0.5
    err = {k: (got[k] - v).norm().item() / max(v.norm().item(), 0 if k == "output" else 1e-3 * total, 1e-30) for k, v in ref.items()}
    err = {k: e if math.isfinite(e) else float("inf") for k, e in err.items()}
    grads = {k: e for k, e in err.items() if k != "output"}
    worst = max(grads, key=grads.get)
    ratio = got[worst].norm().item() / max(ref[worst].norm().item(), 1e-30)
    return err["output"], grads[worst], worst, ratio


def run_pattern(name, size, mode):
    dtype, compiled = MODES[mode]
    torch.manual_seed(0)
    model, inputs = PATTERNS[name](size)
    res = []
    for input_grad in (False, True):   # some bugs only appear when the input needs no gradient, as in real training
        ref = step(copy.deepcopy(model).double(), [x.double() if x.is_floating_point() else x for x in inputs], input_grad)
        if compiled:
            getattr(torch, "compiler", torch._dynamo).reset()
        got = step(copy.deepcopy(model).to("mps"), [x.to("mps") for x in inputs], input_grad, dtype, compiled)
        out, grad, worst, ratio = compare(ref, got)
        res.append({"out_err": out, "grad_err": grad, "worst": worst, "ratio": ratio, "input_grad": input_grad})
    return max(res, key=lambda d: max(d["out_err"], d["grad_err"]))


def quiet_abort():
    """Metal aborts the process on some bugs. Exit at once instead, so macOS shows no "Python quit unexpectedly" window."""
    libc = ctypes.CDLL(None)
    libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    libc.signal(6, ctypes.cast(libc._exit, ctypes.c_void_p))


def main(path):
    from published import PUBLISHED

    done = set()
    if os.path.exists(path):
        done = {json.loads(line)["id"] for line in open(path)}
    jobs = [("env", None)] + [(f"pattern/{n}/{'large' if s else 'small'}/{m}", (run_pattern, n, s, m)) for n in PATTERNS for s in (0, 1) for m in MODES]
    jobs += [(f"published/{n}", (f,)) for n, f in PUBLISHED.items()]
    with open(path, "a") as f:
        for i, job in jobs:
            if i in done:
                continue
            open(path + ".current", "w").write(i)   # if the process dies, run.sh records this job as a crash
            if job is None:
                res = {"torch": torch.__version__, "macos": platform.mac_ver()[0], "chip": os.popen("sysctl -n machdep.cpu.brand_string").read().strip()}
            else:
                try:
                    res = job[0](*job[1:])
                except Exception as e:
                    res = {"error": f"{type(e).__name__}: {' '.join(str(e).split())[:300]}"}
            f.write(json.dumps({"id": i, **res}) + "\n")
            f.flush()
    os.remove(path + ".current")


if __name__ == "__main__":
    quiet_abort()
    main(sys.argv[1])
