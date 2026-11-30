"""
Day 185: Mixed Precision -- 16-Bit Numbers for Speed and Memory, and What They Cost

A float32 number takes 4 bytes; float16 and bfloat16 take 2. Half the bytes
means half the memory and, on hardware built for it, faster arithmetic. The
price is fewer digits: float16 keeps about 3 decimal digits and cannot hold
numbers above 65,504 or below about 6e-8; bfloat16 keeps float32's range but
only about 2 to 3 digits. Mixed precision computes in 16 bits but keeps a
float32 master copy of the weights, and multiplies the loss by a large scale
so that small gradients do not round to zero.

This CPU has no 16-bit arithmetic that numpy uses, so the 16-bit formats are
emulated: every value is rounded to the format after every operation (the
multiplications themselves add up in float32, as GPU tensor cores also do).
bfloat16 is rounded by hand from float32's bits.

  1. the three formats: digits, range, and an accumulator that stops growing
  2. memory, and a trained network run in 16 bits
  3. training in 16 bits: pure, with float32 master weights, with loss scaling
  4. loss scaling: gradients that underflow, and a dynamic scale
  5. speed on this CPU: numpy and PyTorch, matrix products and memory-bound work

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 and 26 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 182 and 184 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day182_exercise as d182                      # Day 182: the pipeline; it imports Day 161
    import day184_exercise as d184                      # Day 184: flatten; it imports Days 170 and 126
d161, d170, d126 = d182.d161, d184.d170, d184.d126      # Day 161: Adult; Day 170: SGD, log loss; Day 126: the network

SIZES = [87, 64, 32, 1]                                 # Day 184's network
ACTS = ["relu", "relu", "linear"]                       # each layer's activation
BATCH, EPOCHS = 128, 10                                 # rows per step; passes over the fitting rows
LRS = (0.1, 0.003)                                      # a usual learning rate, and a small one (see section 3)
SEEDS = (0, 1, 2)                                       # three runs per setting
LAYOUT = {"fp32": (8, 23), "fp16": (5, 10), "bf16": (8, 7)}  # exponent bits and fraction bits of each format


# =============================================================================
# THE PARTS (copied unchanged into day185_exercise.py)
# =============================================================================
def to_bf16(x):                                         # float32 rounded to the nearest bfloat16 (ties to even), kept as float32
    x = np.ascontiguousarray(x, np.float32)                                           # contiguous, so its bits can be viewed
    u = x.view(np.uint32).astype(np.uint64)                                           # the 32 bits as an integer (64-bit: no overflow)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16                                  # round the low 16 bits away, ties to even
    return np.where(np.isnan(x), x, r.astype(np.uint32).view(np.float32))            # nan stays nan


def round_to(x, fmt):                                   # x rounded to fmt ("fp32", "fp16" or "bf16"), stored as float32
    if fmt == "fp32":                                                                 # nothing to round
        return np.asarray(x, np.float32)                                              # as it is
    if fmt == "fp16":                                                                 # IEEE half precision
        with np.errstate(over="ignore"):                                              # above 65,504 becomes inf, silently
            return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)    # numpy's own rounding, and back
    return to_bf16(x)                                                                 # bfloat16, by hand


def from_bits(h, fmt):                                  # the number a bit pattern stands for in fmt
    if fmt == "fp16":                                                                 # 16 bits
        return float(np.array([h], np.uint16).view(np.float16)[0])                    # read as a half
    if fmt == "bf16":                                                                 # 16 bits: float32's top half
        return float(np.array([h << 16], np.uint32).view(np.float32)[0])              # padded with 16 zero bits
    return float(np.array([h], np.uint32).view(np.float32)[0])                        # 32 bits


def format_info(fmt):                                   # spacing above 1, largest, smallest normal and smallest number, from the bits
    e, m = LAYOUT[fmt]; one = (2 ** (e - 1) - 1) << m                                 # exponent and fraction widths; 1.0's pattern
    return dict(eps=from_bits(one + 1, fmt) - 1.0,                                    # the next number after 1, minus 1
                largest=from_bits(((2 ** e - 2) << m) | (2 ** m - 1), fmt),           # top exponent, all fraction bits set
                normal=from_bits(1 << m, fmt), tiny=from_bits(1, fmt))                # full precision ends here; the last step to 0


def forward_lp(net, X, acts, fmt):                      # Day 126's forward, every result rounded to fmt
    A = [round_to(X, fmt)]                                                            # the inputs, rounded
    for (W, b), act in zip(net, acts):                                                # each layer
        Z = round_to(A[-1] @ round_to(W, fmt) + round_to(b, fmt), fmt)                # products added in float32, the result rounded
        A.append(np.maximum(Z, 0) if act == "relu" else Z)                            # ReLU keeps the format; linear keeps Z
    return A                                                                          # every layer's output


def backward_lp(net, A, acts, dout, fmt):               # Day 126's backward, every result rounded to fmt
    grads = [None] * len(net)                                                         # one (dW, db) per layer
    for i in range(len(net) - 1, -1, -1):                                             # last layer first
        dZ = dout * (A[i + 1] > 0) if acts[i] == "relu" else dout                     # through ReLU
        grads[i] = (round_to(A[i].T @ dZ, fmt), round_to(dZ.sum(0), fmt))             # this layer's gradients, rounded
        dout = round_to(dZ @ round_to(net[i][0], fmt).T, fmt)                         # back to the layer below, rounded
    return grads                                                                      # [(dW, db), ...]


class LossScaler:                                       # dynamic loss scaling (Micikevicius et al., 2018)
    def __init__(self, scale=2.0 ** 15, grow_every=1000):  # start high; double after grow_every good steps
        self.scale, self.grow_every = float(scale), grow_every                        # settings
        self.good, self.skipped, self.trace = 0, 0, []                                # good steps in a row; skipped steps; scale per step

    def unscale(self, grads):                           # scaled gradients -> true gradients, or None if any is inf or nan
        self.trace.append(self.scale)                                                 # the scale this step used
        if not all(np.isfinite(g).all() for layer in grads for g in layer):           # an overflow somewhere
            self.scale /= 2; self.good = 0; self.skipped += 1                         # smaller scale; this step is skipped
            return None                                                               # the caller does not step
        self.good += 1                                                                # one more good step
        if self.good % self.grow_every == 0:                                          # a long run of good steps
            self.scale *= 2                                                           # try a larger scale
        return [(gW / self.trace[-1], gb / self.trace[-1]) for gW, gb in grads]       # divided in float32


def train_lp(D, fmt, master, lr, seed, scaler=None, epochs=EPOCHS, batch=BATCH, track=False):  # one training run in fmt
    net = d126.init_net(SIZES, seed); rng = np.random.RandomState(seed + 1)           # Day 126's start; the batch order
    if not master:                                                                    # pure 16-bit: the weights themselves are stored in fmt
        net = [(round_to(W, fmt), round_to(b, fmt)) for W, b in net]                  # rounded once at the start
    lost, flushed = [], []                                                            # per step: updates that vanished; gradients lost to 0
    with np.errstate(all="ignore"):                                                   # overflows are handled, not warned about
        for _ in range(epochs):                                                       # passes over the rows
            o = rng.permutation(len(D["yf"]))                                         # a new order each pass
            for s in range(0, len(o), batch):                                         # each batch
                b = o[s:s + batch]; A = forward_lp(net, D["Xf"][b], ACTS, fmt)        # forward in fmt
                d = d170.bce_logits(A[-1], D["yf"][b])[1]                             # the loss's gradient (float32)
                S = scaler.scale if scaler else 1.0                                   # the loss scale
                g = backward_lp(net, A, ACTS, round_to(d * S, fmt), fmt)              # backward in fmt, scaled
                g = scaler.unscale(g) if scaler else g                                # unscaled; None if it overflowed
                if g is None:                                                         # an overflow
                    continue                                                          # skip the step
                if track:                                                             # measure what fmt lost
                    ref = d126.backward(net, d126.forward(net, D["Xf"][b], ACTS), ACTS, d)[0]  # the float32 gradient
                    flushed.append(sum(((gw == 0) & (rw != 0)).sum() for (gw, _), (rw, _) in zip(g, ref))  # zeros that were not
                                   / max(1, sum((rw != 0).sum() for rw, _ in ref)))   # share of nonzero gradients that became 0
                tried = moved = 0                                                     # weights with a gradient; weights that changed
                for (W, bb), (gW, gb) in zip(net, g):                                 # each layer
                    newW, newb = W - lr * gW, bb - lr * gb                            # the step in float32
                    if not master:                                                    # pure 16-bit: the result is stored in fmt
                        newW, newb = round_to(newW, fmt), round_to(newb, fmt)         # rounded back
                    tried += (gW != 0).sum(); moved += ((newW != W) & (gW != 0)).sum()  # did the step change anything?
                    W[...] = newW; bb[...] = newb                                     # in place
                lost.append(1 - moved / max(tried, 1))                                # share of updates that vanished
        L = forward_lp(net, D["Xv"], ACTS, fmt)[-1]; v = d170.bce_logits(L, D["yv"])[0]  # validation log loss, run in fmt
    return net, dict(loss=float(v), acc=float(((L[:, 0] > 0) == D["yv"]).mean()), lost=float(np.mean(lost)),  # scores,
                     flushed=float(np.mean(flushed)) if flushed else 0.0)             # the network and what happened


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)                          # printed


def setup():                                            # Adult, Week 24's split, Day 161's 87 columns, as float32
    tr, _ = d161.load_adult()                                                         # the training file only
    fit, val = d161.split_rows(len(tr["y"])); ref = {c: tr[c][fit] for c in tr}       # Week 24's split; fitting-row statistics
    X = d161.onehot_matrix(tr, ref).astype(np.float32); y = tr["y"].astype(np.float32)  # 87 columns; the label
    return dict(Xf=X[fit], yf=y[fit], Xv=X[val], yv=y[val])                           # fitting and validation rows


def demo_formats():                                     # section 1
    head("1. THREE FORMATS: DIGITS AND RANGE")                                        # banner
    for f in ("fp32", "fp16", "bf16"):                                                # each format
        i = format_info(f); e, m = LAYOUT[f]                                          # its limits; its layout
        print(f"{f}: {1 + e + m} bits (sign 1, exponent {e}, fraction {m}); spacing above 1 {i['eps']:.3g}; "
              f"largest {i['largest']:.4g}; smallest normal {i['normal']:.3g}; smallest {i['tiny']:.3g}")
    for x in (0.1, 70000.0, 1e-6, 1e-8, 1.0 + 2 ** -9):                               # numbers to store
        got = {f: float(round_to(np.array([x], np.float32), f)[0]) for f in ("fp32", "fp16", "bf16")}  # stored in each
        print(f"{x!r:>22} stored as  " + "  ".join(f"{f} {v:.8g}" for f, v in got.items()))
    for f in ("fp32", "fp16", "bf16"):                                                # an accumulator in each format
        acc = np.float32(0)                                                           # the running total
        for _ in range(30000):                                                        # 30,000 additions of 0.1
            acc = round_to(np.array([acc + np.float32(0.1)]), f)[0]                   # each sum rounded to the format
        print(f"adding 0.1 thirty thousand times in {f}: {float(acc):,.4f} (true 3,000)")
    W = d126.init_net(SIZES, 0)[0][0]                                                 # a real weight matrix
    for f in ("fp16", "bf16"):                                                        # each 16-bit format
        r = np.abs(round_to(W, f) - W) / np.abs(W)                                    # relative rounding error per weight
        print(f"Day 126's first weight matrix stored in {f}: median relative error {np.median(r):.1e}, largest {r.max():.1e}")


def demo_inference(D):                                  # section 2
    head("2. MEMORY, AND A TRAINED NETWORK RUN IN 16 BITS")                           # banner
    n = D["Xf"].size + D["Xv"].size; w = len(d184.flatten(d126.init_net(SIZES, 0)))   # values in the data; weights
    print(f"Adult's 87 columns: {n:,} values = {4 * n / 1e6:.2f} MB in float32, {2 * n / 1e6:.2f} MB in 16 bits "
          f"(numpy float16 array: {D['Xf'].astype(np.float16).nbytes + D['Xv'].astype(np.float16).nbytes:,} bytes); "
          f"network {w:,} weights = {4 * w:,} / {2 * w:,} bytes")
    net, s = train_lp(D, "fp32", True, LRS[0], 0)                                     # a float32 network, trained as usual
    p32 = d126.sigmoid(forward_lp(net, D["Xv"], ACTS, "fp32")[-1][:, 0])              # its probabilities in float32
    for f in ("fp32", "fp16", "bf16"):                                                # the same weights, run in each format
        L = forward_lp(net, D["Xv"], ACTS, f)[-1]; p = d126.sigmoid(L[:, 0])           # logits and probabilities
        print(f"run in {f}: validation log loss {d170.bce_logits(L, D['yv'])[0]:.5f}, accuracy "
              f"{((p > 0.5) == D['yv']).mean():.4f}; largest change in a probability {np.abs(p - p32).max():.1e}; "
              f"decisions changed {((p > 0.5) != (p32 > 0.5)).sum()} of {len(p):,}")
    return net                                                                        # for section 4


def demo_training(D):                                   # section 3
    head("3. TRAINING IN 16 BITS")                                                    # banner
    runs = (("fp32", True, False), ("fp16", False, False), ("fp16", True, False), ("fp16", True, True),  # six variants
            ("bf16", False, False), ("bf16", True, False))                            # format, master weights?, loss scaling?
    out = {}                                                                          # results per learning rate and variant
    for lr in LRS:                                                                    # each learning rate
        print(f"\nlearning rate {lr}, batch {BATCH}, {EPOCHS} epochs; mean over seeds {SEEDS} "
              f"(updates lost: share of weights with a nonzero gradient that did not change)")
        for f, master, scaled in runs:                                                # each variant
            R = [train_lp(D, f, master, lr, s, LossScaler() if scaled else None, track=True)[1] for s in SEEDS]  # 3 runs
            m = {k: float(np.mean([r[k] for r in R])) for k in R[0]}; sd = float(np.std([r["loss"] for r in R]))  # means; spread
            name = f"{f} {'master fp32' if master else 'pure'}{' + loss scaling' if scaled else ''}"  # its label
            out[(lr, name)] = (m, sd)                                                 # kept
            print(f"  {name:<30} log loss {m['loss']:.4f} ({sd:.4f}), accuracy {m['acc']:.4f}; "
                  f"updates lost {m['lost']:.3f}; gradients flushed to 0 {m['flushed']:.5f}")
    return out                                                                        # for the figure


def demo_scaling(D, net):                               # section 4
    head("4. LOSS SCALING: GRADIENTS THAT UNDERFLOW")                                 # banner
    X, y = D["Xf"], D["yf"]; A32 = forward_lp(net, X, ACTS, "fp32")                   # all 24,130 fitting rows at once
    d = d170.bce_logits(A32[-1], y)[1]; g32 = d184.flatten(d126.backward(net, A32, ACTS, d)[0])  # the float32 gradient
    info = format_info("fp16")                                                        # fp16's limits
    print(f"one gradient over all {len(y):,} fitting rows of section 2's trained network: the loss gradient per row is "
          f"(p - y) / {len(y):,}; median |value| {np.median(np.abs(d)):.1e}; below fp16's smallest normal "
          f"({info['normal']:.1e}): {(np.abs(d) < info['normal']).mean():.3f}; below half its smallest number: "
          f"{(np.abs(d) < info['tiny'] / 2).mean():.3f}")
    A = forward_lp(net, X, ACTS, "fp16"); rows = []                                   # the forward pass in fp16
    for k in (0, 4, 8, 12, 16, 20, 24, 28):                                           # scales 2^0 ... 2^28
        S = 2.0 ** k; top = round_to(d * S, "fp16")                                   # the scaled loss gradient, in fp16
        with np.errstate(all="ignore"):                                               # overflow is the point at large S
            g = d184.flatten(backward_lp(net, A, ACTS, top, "fp16")) / S              # backward in fp16, then unscaled
        ok = bool(np.isfinite(g).all())                                               # did anything overflow?
        err = float(np.linalg.norm(g - g32) / np.linalg.norm(g32)) if ok else float("nan")  # error against float32
        rows.append((k, err, float((top == 0).mean()), ok))                           # kept
        print(f"scale 2^{k:<2}: loss gradients rounded to 0 {(top == 0).mean():.3f}; "
              + (f"gradient error {err:.2e}" if ok else "overflow: inf in the gradient (the step would be skipped)"))
    A = forward_lp(net, X, ACTS, "bf16"); gb = d184.flatten(backward_lp(net, A, ACTS, round_to(d, "bf16"), "bf16"))  # bf16, no scale
    print(f"bf16, no scale: loss gradients rounded to 0 {(round_to(d, 'bf16') == 0).mean():.3f}; gradient error "
          f"{np.linalg.norm(gb - g32) / np.linalg.norm(g32):.2e}")
    sc = LossScaler(scale=2.0 ** 24, grow_every=20)                                   # a dynamic scale, started too high
    _, s = train_lp(D, "fp16", True, 1.0, 0, sc, epochs=10, batch=4096)               # large batches: small per-row gradients
    print(f"dynamic scale, fp16 with master weights, batch 4,096, lr 1.0: started at 2^24, steps {len(sc.trace)}, "
          f"skipped {sc.skipped}, final scale 2^{np.log2(sc.scale):.0f}; validation log loss {s['loss']:.4f}")
    return rows, sc.trace                                                             # for the figure


def timed(f, reps=5):                                   # median milliseconds of f() over reps runs, after one warm-up
    f(); ts = []                                                                      # warm-up
    for _ in range(reps):                                                             # the timed runs
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)            # one run
    return float(np.median(ts)) * 1e3                                                 # milliseconds


def demo_speed():                                       # section 5
    head("5. SPEED ON THIS CPU")                                                      # banner
    rng = np.random.RandomState(0); out = {}                                          # random inputs; results
    a, W = rng.randn(8192, 87).astype(np.float32), rng.randn(87, 256).astype(np.float32)  # Day 184's wide layer, 8,192 rows
    a16, W16 = a.astype(np.float16), W.astype(np.float16)                             # the same in float16
    out["numpy matmul"] = (timed(lambda: a @ W), timed(lambda: a16 @ W16, 3))         # float32, float16
    big = np.ones(50_000_000, np.float32); big16 = big.astype(np.float16)             # 50 million numbers
    out["numpy add"] = (timed(lambda: big + big), timed(lambda: big16 + big16, 3))    # memory-bound work
    what = {"numpy matmul": "8,192 x 87 @ 87 x 256", "numpy add": "50M elements + itself"}  # what each one does
    for k, (t32, t16) in out.items():                                                 # print both
        print(f"{k:<13} ({what[k]}): float32 {t32:8.2f} ms, float16 {t16:8.2f} ms ({t16 / t32:.1f}x)")  # and the ratio
    try:                                                                              # PyTorch, if installed
        import torch                                                                  # a library with its own 16-bit kernels
    except ImportError:                                                               # not installed
        print("PyTorch not installed: its timings are skipped"); return out           # numpy only
    torch.set_num_threads(4)                                                          # the same 4 threads as numpy's BLAS
    for name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16)):  # each type
        x = torch.randn(2048, 2048, dtype=dt); v = torch.ones(50_000_000, dtype=dt)   # a square matrix; 50 million numbers
        out[f"torch {name}"] = (timed(lambda: x @ x, 9), timed(lambda: v + v, 9))     # matmul; add (9 runs each)
        print(f"torch {torch.__version__} {name:<8}: 2,048 x 2,048 matmul {out[f'torch {name}'][0]:7.2f} ms; "
              f"add of 50M elements ({v.element_size() * v.numel() / 1e6:.0f} MB) {out[f'torch {name}'][1]:6.2f} ms")
    return out                                                                        # for the figure


def plot_results(tr, sc, trace, sp):                    # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))                                   # 2 x 2 panels
    a = ax[0, 0]; names = [n for (lr, n) in tr if lr == LRS[0]]; x = np.arange(len(names))  # panel 1: training
    for j, (lr, c) in enumerate(zip(LRS, ("#4a7bb7", "#dd8452"))):                    # each learning rate
        v = [tr[(lr, n)][0]["loss"] for n in names]                                   # mean log loss per variant
        a.bar(x + (j - 0.5) * 0.4, v, 0.4, color=c, label=f"lr {lr}")                 # bars
        for i, t in enumerate(v):                                                     # each bar
            a.text(i + (j - 0.5) * 0.4, t + 0.004, f"{t:.3f}", ha="center", fontsize=7.5)  # its value
    a.set_xticks(x); a.set_xticklabels([n.replace(" + ", "\n+ ").replace(" ", "\n", 1) for n in names], fontsize=8)  # labels
    a.set_ylim(0.3, 0.62); a.set_ylabel("validation log loss"); a.legend(fontsize=8.5, loc="upper left")  # axes
    a.set_title("3. Training in 16 bits (mean of 3 seeds)", fontsize=10)             # title
    a = ax[0, 1]; ok = [r for r in sc if r[3]]                                        # panel 2: loss scaling
    a.plot([r[0] for r in ok], [r[1] for r in ok], "o-", color="#4a7bb7", label="fp16 gradient error")  # error by scale
    a.plot([r[0] for r in sc], [r[2] for r in sc], "s--", color="#c44e52", label="share of loss gradients rounded to 0")  # flushed
    for r in sc:                                                                      # overflowing scales
        if not r[3]:                                                                  # inf in the gradient
            a.axvline(r[0], color="#999999", ls=":"); a.text(r[0] - 0.9, 0.5, "overflow", rotation=90, fontsize=8.5, va="center", transform=a.get_xaxis_transform())  # marked
    a.set_yscale("log"); a.set_xlabel("loss scale (log2)"); a.legend(fontsize=8.5, loc="lower left")  # axes
    a.set_title("4. One full-batch gradient in fp16 at different loss scales", fontsize=10)  # title
    a = ax[1, 0]; a.step(range(len(trace)), np.log2(trace), where="post", color="#55a868")  # panel 3: dynamic scale
    a.set_xlabel("step"); a.set_ylabel("loss scale (log2)")                           # axes
    a.set_title("4. A dynamic loss scale started at 2^24 (halved on overflow)", fontsize=10)  # title
    a = ax[1, 1]; keys = list(sp)                                                     # panel 4: speed
    if any(k.startswith("torch") for k in keys):                                      # PyTorch ran
        base = sp["torch float32"]                                                    # float32's times
        lab = ["numpy matmul\nfp16", "numpy add\nfp16", "torch matmul\nbf16", "torch matmul\nfp16",  # bar labels,
               "torch add\nbf16", "torch add\nfp16"]                                  # bar labels
        val = [sp["numpy matmul"][1] / sp["numpy matmul"][0], sp["numpy add"][1] / sp["numpy add"][0],  # numpy,
               sp["torch bfloat16"][0] / base[0], sp["torch float16"][0] / base[0],  # torch matmul,
               sp["torch bfloat16"][1] / base[1], sp["torch float16"][1] / base[1]]   # time relative to float32
        a.bar(range(len(val)), val, color=["#c44e52", "#c44e52", "#4a7bb7", "#4a7bb7", "#55a868", "#55a868"])  # bars
        for i, t in enumerate(val):                                                   # each bar
            a.text(i, t * 1.1, f"{t:.2f}x", ha="center", fontsize=8.5)                # its value
        a.axhline(1, color="#555555", lw=1); a.set_yscale("log"); a.set_ylim(0.2, max(val) * 3)  # float32 = 1
        a.set_xticks(range(len(val))); a.set_xticklabels(lab, fontsize=8)             # labels
    a.set_ylabel("time relative to float32 (log scale)")                              # axis
    a.set_title("5. Speed on this CPU: 16 bits against float32", fontsize=10)         # title
    fig.suptitle("Day 185: mixed precision on Adult, emulated on a CPU", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "mixed_precision_results.png"), dpi=130); plt.close(fig)  # saved


def draw_diagram():                                     # one mixed-precision step
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 2.6, 2.2, 1.3, "master weights\nfloat32", "#dbe8f5")                     # master copy
    box(3.0, 2.6, 2.2, 1.3, "rounded copy\n16 bits", "#fff1cc")                       # the 16-bit copy
    box(5.8, 2.6, 2.4, 1.3, "forward pass\n16 bits (products\nadded in float32)", "#fff1cc")  # forward
    box(8.8, 2.6, 2.2, 1.3, "loss x S\n(S: the loss\nscale)", "#f5dbdb")              # scaling
    box(11.6, 2.6, 2.2, 1.3, "backward pass\n16 bits", "#fff1cc")                     # backward
    box(11.6, 0.4, 2.2, 1.3, "gradients / S\nin float32", "#f5dbdb")                  # unscale
    box(8.0, 0.4, 2.8, 1.3, "any inf or nan?\nyes: halve S, skip\nno: keep S", "#e3f1dc")  # check
    box(3.8, 0.4, 3.4, 1.3, "update the master\nweights in float32\n(small steps survive)", "#dbe8f5")  # update
    arrow(2.4, 3.25, 3.0, 3.25); arrow(5.2, 3.25, 5.8, 3.25); arrow(8.2, 3.25, 8.8, 3.25); arrow(11.0, 3.25, 11.6, 3.25)  # top row
    arrow(12.7, 2.6, 12.7, 1.7); arrow(11.6, 1.05, 10.8, 1.05); arrow(8.0, 1.05, 7.2, 1.05); arrow(3.8, 1.05, 1.3, 2.6)  # back round
    ax.set_title("Day 185: one mixed-precision step -- compute in 16 bits, keep the weights and the step in 32", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "mixed_precision_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # the whole run's clock
    D = setup()                                                                       # the data
    demo_formats()                                                                    # section 1
    net = demo_inference(D)                                                           # section 2
    tr = demo_training(D)                                                             # section 3
    sc, trace = demo_scaling(D, net)                                                  # section 4
    sp = demo_speed()                                                                 # section 5
    plot_results(tr, sc, trace, sp); draw_diagram()                                   # the figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # the whole run


if __name__ == "__main__":  # run every section
    main()                  # in order
