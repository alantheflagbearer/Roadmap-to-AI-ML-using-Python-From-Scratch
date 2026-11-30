"""
Day 186: Quantization -- Fewer Bits per Weight: Size, Speed and Accuracy

A trained network's weights are float32: 4 bytes each. Quantization stores
them as small integers instead -- 8 bits, or fewer -- plus one float scale
per group of weights: w is approximately scale x q, with q a whole number.
An 8-bit model is about a quarter of the size, and on hardware with integer
instructions the arithmetic is faster too. The price is rounding error, which
grows as the bits shrink.

Today's network is Day 184's (87 -> 64 -> 32 -> 1) trained on Adult with
Day 185's train_lp in float32, three times with three seeds.

  1. one array in fewer bits: error by bit width, per tensor or per column,
     an outlier, symmetric or not, and real packed bytes
  2. post-training quantization of the weights: 8 down to 2 bits
  3. integer inference: int8 weights and activations, calibration, and the
     accumulator (int32, and what int16 would do)
  4. quantization-aware training: training through the rounding
  5. size and speed in PyTorch: its int8 kernels on this CPU

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 27 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes; BytesIO for saved models
import sys                                             # sys: the import path
import time                                            # time: timings
import warnings                                        # warnings: PyTorch's deprecation notice, shown once in our own words

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 182 and 185 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day182_exercise as d182                      # Day 182: the pipeline; it imports Day 161
    import day185_exercise as d185                      # Day 185: train_lp; it imports Days 184, 170 and 126
d161, d170, d126 = d182.d161, d185.d170, d185.d126      # Day 161: Adult; Day 170: log loss; Day 126: the network

SIZES, ACTS, BATCH = d185.SIZES, d185.ACTS, d185.BATCH  # Day 185's network and batch size
SEEDS = (0, 1, 2)                                       # three trained networks
BITS = (8, 6, 4, 3, 2)                                  # bit widths tried
QAT_LR, QAT_EPOCHS = 0.01, 2                            # fine-tuning: learning rate and passes
CAL_ROWS, PCT = (64, 2048), 0.1                         # calibration set sizes; percentile clipping (0.1% each end)


# =============================================================================
# THE PARTS (copied unchanged into day186_exercise.py)
# =============================================================================
def qparams(lo, hi, bits, symmetric):                   # scale and zero point mapping the range [lo, hi] onto bits-bit integers
    lo = np.minimum(np.asarray(lo, np.float64), 0); hi = np.maximum(np.asarray(hi, np.float64), 0)  # the range always holds 0
    if symmetric:                                                                     # q in [-(2^(b-1) - 1), 2^(b-1) - 1], zero point 0
        scale = np.maximum(np.maximum(-lo, hi), 1e-12) / (2 ** (bits - 1) - 1); zp = np.zeros_like(scale)  # the larger side sets it
    else:                                                                             # q in [0, 2^b - 1], 0 moved to the zero point
        scale = np.maximum(hi - lo, 1e-12) / (2 ** bits - 1); zp = np.round(-lo / scale)  # the whole range used
    return scale.astype(np.float32), zp.astype(np.int32)                              # works per tensor (scalars) or per column (arrays)


def quantize(x, scale, zp, bits, symmetric):            # x as integers: round(x / scale) + zero point, clipped to the range
    lo, hi = (-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1) if symmetric else (0, 2 ** bits - 1)  # the integer range
    return np.clip(np.round(x / scale) + zp, lo, hi).astype(np.int32)                 # held in int32 for arithmetic


def dequantize(q, scale, zp):                           # integers back to approximate values
    return ((q - zp) * scale).astype(np.float32)                                      # scale x (q - zero point)


def quantize_net(net, bits, per_channel):               # every weight matrix quantized symmetrically; biases stay float32
    out = []                                                                          # one dict per layer
    for W, b in net:                                                                  # each layer
        lo, hi = (W.min(0), W.max(0)) if per_channel else (W.min(), W.max())          # one range per output column, or one in all
        s, z = qparams(lo, hi, bits, True)                                            # its scale(s)
        out.append(dict(q=quantize(W, s, z, bits, True), s=s, b=b.copy(), bits=bits))  # integers, scale(s), bias, width
    return out                                                                        # the quantized network


def dq_net(qnet):                                       # a quantized network as Day 126's float network, for its forward
    return [(dequantize(L["q"], L["s"], 0), L["b"]) for L in qnet]                   # scale x q per layer


def pack_bits(q, bits):                                 # symmetric bits-bit integers packed tightly into bytes
    u = (q.ravel() + 2 ** (bits - 1)).astype(np.uint16)                               # shifted to 0 .. 2^b - 1
    b = (u[:, None] >> np.arange(bits - 1, -1, -1)) & 1                               # each integer's bits, most significant first
    return np.packbits(b.astype(np.uint8).ravel()).tobytes()                          # 8 bits to a byte


def unpack_bits(buf, bits, shape):                      # pack_bits undone
    n = int(np.prod(shape)); b = np.unpackbits(np.frombuffer(buf, np.uint8))[:n * bits]  # the bits, padding dropped
    u = (b.reshape(n, bits).astype(np.int32) << np.arange(bits - 1, -1, -1)).sum(1)   # each integer rebuilt
    return (u - 2 ** (bits - 1)).reshape(shape)                                       # shifted back


def net_bytes(qnet):                                    # bytes to store a quantized network: packed integers, scales, biases
    return sum(len(pack_bits(L["q"], L["bits"])) + 4 * L["s"].size + 4 * L["b"].size for L in qnet)  # scales and biases in float32


def calibrate(net, X, acts, pct=None):                  # each layer's input range, from a float run on calibration rows
    r = []                                                                            # one (lo, hi) per layer
    for a in d126.forward(net, X, acts)[:-1]:                                         # each layer's input
        r.append((float(np.percentile(a, pct)), float(np.percentile(a, 100 - pct))) if pct else (float(a.min()), float(a.max())))  # clipped or not
    return r                                                                          # the ranges


def forward_int(qnet, X, acts, ranges, acc_dtype=np.int32):  # integer inference: uint8 activations, int8 weights, integer sums
    a, accs = X, []                                                                   # the input; each layer's integer sums
    for L, act, (lo, hi) in zip(qnet, acts, ranges):                                  # each layer
        sx, zx = qparams(lo, hi, 8, False)                                            # the activation's scale and zero point
        qx = quantize(a, sx, zx, 8, False)                                            # activations as 0..255
        acc = (qx - zx).astype(acc_dtype) @ L["q"].astype(acc_dtype)                  # integer products added in acc_dtype
        accs.append(acc)                                                              # kept, to inspect
        z = acc.astype(np.float32) * (sx * L["s"]) + L["b"]                           # back to real values; the bias added
        a = np.maximum(z, 0) if act == "relu" else z                                  # the activation
    return a, accs                                                                    # logits (float), and the sums


def train_qat(D, net, bits, lr, epochs, seed, aware=True, batch=BATCH):  # fine-tune; aware: through quantized weights
    net = [(W.copy(), b.copy()) for W, b in net]; rng = np.random.RandomState(seed + 7)  # a copy; the batch order
    for _ in range(epochs):                                                           # passes over the rows
        o = rng.permutation(len(D["yf"]))                                             # a new order each pass
        for s in range(0, len(o), batch):                                             # each batch
            i = o[s:s + batch]                                                        # its rows
            use = dq_net(quantize_net(net, bits, True)) if aware else net             # the weights the forward sees
            A = d126.forward(use, D["Xf"][i], ACTS); d = d170.bce_logits(A[-1], D["yf"][i])[1]  # forward; the loss's gradient
            g = d126.backward(use, A, ACTS, d)[0]                                     # gradients at the quantized weights
            for (W, b), (gW, gb) in zip(net, g):                                      # straight-through: applied to the float weights
                W -= lr * gW; b -= lr * gb                                            # in place
    return net                                                                        # float weights, to be quantized


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)                          # printed


def setup():                                            # Adult, Week 24's split, Day 161's 87 columns, three trained networks
    tr, _ = d161.load_adult()                                                         # the training file only
    fit, val = d161.split_rows(len(tr["y"])); ref = {c: tr[c][fit] for c in tr}       # Week 24's split; fitting-row statistics
    X = d161.onehot_matrix(tr, ref).astype(np.float32); y = tr["y"].astype(np.float32)  # 87 columns; the label
    D = dict(Xf=X[fit], yf=y[fit], Xv=X[val], yv=y[val])                              # fitting and validation rows
    nets = [d185.train_lp(D, "fp32", True, 0.1, s)[0] for s in SEEDS]                 # Day 185's float32 run, three seeds
    return D, nets                                                                    # data and networks


def scores(L, y, ref=None):                             # log loss, accuracy, and decisions that differ from ref's
    ch = int(((L[:, 0] > 0) != (ref[:, 0] > 0)).sum()) if ref is not None else 0      # flipped decisions
    return d170.bce_logits(L, y)[0], float(((L[:, 0] > 0) == y).mean()), ch           # the three


def rel(a, b):                                          # relative error of a against b
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))                           # one number


def demo_array(D, nets):                                # section 1
    head("1. ONE ARRAY IN FEWER BITS")                                                # banner
    W = nets[0][0][0]; out = {}                                                       # the first trained weight matrix (87 x 64)
    print(f"the first trained weight matrix: {W.shape[0]} x {W.shape[1]}, values from {W.min():.3f} to {W.max():.3f}")
    for bits in BITS:                                                                 # each width
        e = [rel(dq_net(quantize_net(nets[0], bits, pc))[0][0], W) for pc in (False, True)]  # one scale, or one per column
        out[bits] = e                                                                 # for the figure
        print(f"{bits} bits: {2 ** bits - 1:3d} levels; relative error with one scale {e[0]:.2e}, "
              f"with one scale per column {e[1]:.2e}")                               # the error
    s, z = qparams(W.min(0), W.max(0), 8, True); q = quantize(W, s, z, 8, True)       # 8 bits per column
    print(f"8 bits per column: largest error {np.abs(dequantize(q, s, z) - W).max(0).max():.2e}, "
          f"half the largest scale {s.max() / 2:.2e} (rounding moves a value at most half a step)")
    W2 = W.copy(); W2[0, 0] = 10 * np.abs(W).max(); keep = np.ones(W.shape, bool); keep[0, 0] = False  # one outlier, 10x the largest
    for pc in (False, True):                                                          # one scale, or per column
        s, z = qparams(*((W2.min(0), W2.max(0)) if pc else (W2.min(), W2.max())), 8, True)  # its scale(s)
        e = rel(dequantize(quantize(W2, s, z, 8, True), s, z)[keep], W2[keep])        # error on the other weights
        print(f"one weight set to {W2[0, 0]:.2f}: 8-bit error on the other weights, "
              f"{'one scale per column' if pc else 'one scale':<20} {e:.2e}")
    a = d126.forward(nets[0], D["Xv"], ACTS)[1]                                       # first hidden layer's outputs (ReLU: all >= 0)
    for sym in (True, False):                                                         # symmetric, or with a zero point
        s, z = qparams(a.min(), a.max(), 8, sym)                                      # its scale
        print(f"ReLU outputs (0 to {a.max():.2f}) in 8 bits, {'symmetric ' if sym else 'asymmetric'}: "
              f"relative error {rel(dequantize(quantize(a, s, z, 8, sym), s, z), a):.2e}, "
              f"step {float(s):.4f}")                                                 # half the range wasted, or not
    for bits in (8, 4, 3):                                                            # real packed bytes
        L = quantize_net(nets[0], bits, True)[0]; buf = pack_bits(L["q"], bits)       # layer 1 packed
        print(f"layer 1 in {bits} bits: {len(buf):,} bytes packed against {4 * W.size:,} in float32; "
              f"unpacks to the same integers: {np.array_equal(unpack_bits(buf, bits, W.shape), L['q'])}")
    return out                                                                        # for the figure


def demo_ptq(D, nets):                                  # section 2
    head("2. POST-TRAINING QUANTIZATION OF THE WEIGHTS")                              # banner
    f32 = [scores(d126.forward(n, D["Xv"], ACTS)[-1], D["yv"]) for n in nets]         # the float networks
    nb = sum(W.size + b.size for W, b in nets[0])                                     # weights and biases
    print(f"float32: validation log loss {np.mean([r[0] for r in f32]):.4f}, accuracy {np.mean([r[1] for r in f32]):.4f} "
          f"(mean of {len(nets)} networks); {nb:,} numbers = {4 * nb:,} bytes")      # the reference
    print("weights quantized, biases kept in float32; mean of 3 networks; decisions changed out of "
          f"{len(D['yv']):,} validation rows")                                       # what the table shows
    out = {}                                                                          # results by (bits, per column)
    for bits in BITS:                                                                 # each width
        for pc in (False, True):                                                      # one scale, or one per column
            R = []                                                                    # per network
            for n in nets:                                                            # each network
                ref = d126.forward(n, D["Xv"], ACTS)[-1]; qn = quantize_net(n, bits, pc)  # float logits; quantized network
                R.append(scores(d126.forward(dq_net(qn), D["Xv"], ACTS)[-1], D["yv"], ref) + (net_bytes(qn),))  # its scores
            m = np.mean(R, 0); out[(bits, pc)] = m                                    # the means
            print(f"  {bits} bits, {'per column' if pc else 'one scale ':<10}: log loss {m[0]:.4f}, accuracy {m[1]:.4f}, "
                  f"decisions changed {m[2]:5.1f}; {int(m[3]):,} bytes ({4 * nb / m[3]:.1f}x smaller)")
    return out, float(np.mean([r[0] for r in f32])), 4 * nb                           # for the figure


def demo_integer(D, nets):                              # section 3
    head("3. INTEGER INFERENCE: INT8 WEIGHTS AND ACTIVATIONS")                        # banner
    n = nets[0]; qn = quantize_net(n, 8, True)                                        # network 1, 8 bits per column
    cal = D["Xf"][np.random.RandomState(5).choice(len(D["yf"]), max(CAL_ROWS), replace=False)]  # calibration rows (fitting set)
    ranges = calibrate(n, cal, ACTS)                                                  # each layer's input range
    print("input range of each layer on 2,048 calibration rows: "
          + ", ".join(f"[{lo:.2f}, {hi:.2f}]" for lo, hi in ranges))                 # min and max
    sx, zx = qparams(*ranges[0], 8, False); qx = quantize(D["Xv"], sx, zx, 8, False)  # layer 1's input as integers
    acc = (qx - zx) @ qn[0]["q"]                                                      # integer sums (int32)
    exact = dequantize(qx, sx, zx).astype(np.float64) @ dequantize(qn[0]["q"], qn[0]["s"], 0).astype(np.float64)  # in float64
    print(f"layer 1: integer sums x (activation scale x weight scale) against the float64 product of the dequantized "
          f"values: largest relative difference {np.abs(acc * (sx * qn[0]['s']) - exact).max() / np.abs(exact).max():.1e}")
    L, accs = forward_int(qn, D["Xv"], ACTS, ranges)                                  # the whole network in integers
    print("int32 holds sums up to 2,147,483,647; int16 only up to 32,767")            # the two limits
    for i, a in enumerate(accs):                                                      # each layer's sums
        print(f"  layer {i + 1}: largest integer sum {int(np.abs(a).max()):,}; "
              f"share beyond int16 {(np.abs(a) > 32767).mean():.4f} ({int((np.abs(a) > 32767).sum()):,} sums)")
    L16, _ = forward_int(qn, D["Xv"], ACTS, ranges, np.int16)                         # the same with int16 sums (numpy wraps around)
    ref = d126.forward(n, D["Xv"], ACTS)[-1]                                          # float logits
    for name, LL in (("int32 sums", L), ("int16 sums", L16)):                         # both
        v, a, ch = scores(LL, D["yv"], ref)                                           # scores
        print(f"network 1 in int8 with {name}: log loss {v:.4f}, accuracy {a:.4f}, decisions changed {ch:,}")
    print("calibration (mean of 3 networks; decisions changed against each float32 network):")  # the table
    out = {}                                                                          # results
    rng = np.random.RandomState(5)                                                    # calibration rows
    for k in CAL_ROWS:                                                                # each size
        cal = D["Xf"][rng.choice(len(D["yf"]), k, replace=False)]                     # k fitting rows
        for pct in (None, PCT):                                                       # min-max, or percentiles
            R = [scores(forward_int(quantize_net(m, 8, True), D["Xv"], ACTS, calibrate(m, cal, ACTS, pct))[0],  # int8 logits,
                        D["yv"], d126.forward(m, D["Xv"], ACTS)[-1]) for m in nets]   # each network
            out[(k, pct)] = np.mean(R, 0)                                             # the means
            print(f"  {k:>5,} rows, {'min to max' if pct is None else f'{pct}% clipped each end':<21}: log loss {out[(k, pct)][0]:.4f}, "
                  f"accuracy {out[(k, pct)][1]:.4f}, decisions changed {out[(k, pct)][2]:.1f}")
    r1, r2 = calibrate(n, cal, ACTS)[0], calibrate(n, cal, ACTS, PCT)[0]              # layer 1's input range, both ways
    print(f"layer 1's input range on 2,048 rows: min to max [{r1[0]:.2f}, {r1[1]:.2f}], clipped [{r2[0]:.2f}, {r2[1]:.2f}]")
    big = (D["Xv"] > r2[1]).any(1).mean()                                             # validation rows with a value above the clip
    print(f"validation rows with some input above the clipped maximum: {big:.3f}")    # how many rows lose information
    return out                                                                        # for the figure


def demo_qat(D, nets):                                  # section 4
    head("4. QUANTIZATION-AWARE TRAINING")                                            # banner
    ev = lambda m: scores(d126.forward(m, D["Xv"], ACTS)[-1], D["yv"])[0]             # validation log loss of a float network
    base = np.mean([ev(n) for n in nets])                                             # the float networks
    tuned = [train_qat(D, n, 8, QAT_LR, QAT_EPOCHS, i, aware=False) for i, n in enumerate(nets)]  # plain fine-tuning (bits unused)
    ft = np.mean([ev(m) for m in tuned])                                              # its float score
    print(f"float32: trained {base:.4f}; after {QAT_EPOCHS} more epochs at learning rate {QAT_LR}: {ft:.4f} "
          f"(the fair reference for anything fine-tuned)")
    print("quantized weights per column, mean of 3 networks (validation log loss):")  # the table
    out = {}                                                                          # results
    for bits in (4, 3, 2):                                                            # low widths
        ptq = np.mean([ev(dq_net(quantize_net(n, bits, True))) for n in nets])         # quantize the trained network
        ftq = np.mean([ev(dq_net(quantize_net(m, bits, True))) for m in tuned])        # fine-tune, then quantize
        qat = [train_qat(D, n, bits, QAT_LR, QAT_EPOCHS, i) for i, n in enumerate(nets)]  # fine-tune through the rounding
        qq = np.mean([ev(dq_net(quantize_net(m, bits, True))) for m in qat])           # then quantize
        sh = np.mean([ev(m) for m in qat])                                            # its float weights, unquantized
        out[bits] = (ptq, ftq, qq)                                                    # for the figure
        print(f"  {bits} bits: quantized after training {ptq:.4f}; fine-tuned, then quantized {ftq:.4f}; "
              f"quantization-aware {qq:.4f} (its float weights alone: {sh:.4f})")
    return out, base, ft                                                              # for the figure


def to_torch(net):                                      # Day 126's network as a PyTorch model with the same weights
    import torch                                                                      # imported here: optional
    layers = []                                                                       # the modules
    for (W, b), act in zip(net, ACTS):                                                # each layer
        lin = torch.nn.Linear(*W.shape)                                               # in -> out
        with torch.no_grad():                                                         # plain copies, no gradient tracking
            lin.weight.copy_(torch.from_numpy(W.T.copy())); lin.bias.copy_(torch.from_numpy(b.copy()))  # PyTorch stores W transposed
        layers += [lin] + ([torch.nn.ReLU()] if act == "relu" else [])                # and the activation
    return torch.nn.Sequential(*layers)                                               # the model


def bench(fns, reps):                                   # median ms of each function, timed in interleaved rounds
    for f in fns.values():                                                            # one warm-up each
        f()                                                                           # run
    ts = {k: [] for k in fns}                                                         # times per function
    for _ in range(reps):                                                             # rounds: this CPU's speed drifts
        for k, f in fns.items():                                                      # each function once per round
            t0 = time.perf_counter(); f(); ts[k].append(time.perf_counter() - t0)     # timed
    return {k: float(np.median(v)) * 1e3 for k, v in ts.items()}                     # medians in ms


def saved_bytes(model):                                 # bytes of a model's saved state_dict
    import torch                                                                      # imported here: optional
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell()        # saved to memory, measured


def demo_torch(D, nets):                                # section 5
    head("5. SIZE AND SPEED IN PYTORCH")                                              # banner
    rng = np.random.RandomState(0); A = rng.randn(256, 1024).astype(np.float32); B = rng.randn(1024, 1024).astype(np.float32)  # one wide layer
    Ai, Bi = np.round(A * 30).astype(np.int8), np.round(B * 30).astype(np.int8)       # int8 versions
    t = bench({"f32": lambda: A @ B, "int": lambda: Ai.astype(np.int32) @ Bi.astype(np.int32)}, 3)  # numpy's two paths
    print(f"numpy, 256 x 1,024 @ 1,024 x 1,024: float32 {t['f32']:.2f} ms, int8 (summed in int32) {t['int']:.2f} ms "
          f"({t['int'] / t['f32']:.0f}x slower: numpy has no fast integer matrix product)")
    out = {"numpy": (t["f32"], t["int"])}                                             # for the figure
    try:                                                                              # PyTorch, if installed
        import torch                                                                  # its int8 kernels
    except ImportError:                                                               # not installed
        print("PyTorch not installed: its part is skipped"); return out              # numpy only
    torch.set_num_threads(4); torch.manual_seed(0)                                    # 4 threads, as numpy; fixed weights
    with warnings.catch_warnings():                                                   # quantize_dynamic warns that it is deprecated
        warnings.simplefilter("ignore")                                               # said once, below, instead
        Q = lambda m: torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)  # int8 weights; activations at run time
        m = to_torch(nets[0]).eval(); mq = Q(m)                                       # network 1, float and int8
        wide = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 1024),  # three 1,024-wide layers
                                   torch.nn.ReLU(), torch.nn.Linear(1024, 1024)).eval()  # a wider model, to see speed
        wq = Q(wide)                                                                  # its int8 version
    print(f"PyTorch {torch.__version__}, engine {torch.backends.quantized.engine}: torch.ao.quantization.quantize_dynamic "
          f"(this version warns it is deprecated in favour of the torchao library)")
    Xv = torch.from_numpy(D["Xv"])                                                    # validation rows
    with torch.no_grad():                                                             # inference only
        L32, L8 = m(Xv).numpy(), mq(Xv).numpy()                                       # float and int8 logits
    mine = forward_int(quantize_net(nets[0], 8, False), D["Xv"], ACTS, calibrate(nets[0], D["Xv"], ACTS))[0]  # ours: one scale, ranges from the batch
    print(f"network 1 float32 in PyTorch equals numpy's: largest difference "
          f"{np.abs(L32 - d126.forward(nets[0], D['Xv'], ACTS)[-1]).max():.1e}")
    for name, a, b in (("ours against float32", mine, L32), ("PyTorch's against float32", L8, L32),  # each int8 version against float,
                       ("PyTorch's against ours", L8, mine)):                         # three pairs
        print(f"int8, {name:<25}: largest difference in a probability "
              f"{np.abs(d126.sigmoid(a) - d126.sigmoid(b)).max():.1e}; decisions that differ {int(((a > 0) != (b > 0)).sum())}")
    print(f"weight scale of layer 1: ours {float(quantize_net(nets[0], 8, False)[0]['s']):.6f}, "
          f"PyTorch's {mq[0].weight().q_scale():.6f}")                               # slightly different grids
    v32, v8 = scores(L32, D["yv"]), scores(L8, D["yv"], L32)                          # scores
    print(f"PyTorch float32: log loss {v32[0]:.4f}; int8: log loss {v8[0]:.4f}, decisions changed {v8[2]}")
    for name, a, b in (("network 1", m, mq), ("wide model", wide, wq)):               # both models
        print(f"{name}: saved state_dict {saved_bytes(a):,} bytes in float32, {saved_bytes(b):,} in int8 "
              f"({saved_bytes(a) / saved_bytes(b):.1f}x smaller)")
    x1, x256 = torch.randn(1, 1024), torch.randn(256, 1024)                           # one row; 256 rows
    with torch.no_grad():                                                             # inference only
        t = bench({"adult f32": lambda: m(Xv), "adult int8": lambda: mq(Xv),          # network 1 on 6,032 rows
                   "256 f32": lambda: wide(x256), "256 int8": lambda: wq(x256),       # the wide model, 256 rows
                   "1 f32": lambda: [wide(x1) for _ in range(100)], "1 int8": lambda: [wq(x1) for _ in range(100)]}, 15)  # one row, 100 times
    t["1 f32"] /= 100; t["1 int8"] /= 100                                             # per call
    for k, what in (("adult", f"network 1, {len(D['yv']):,} rows"), ("256", "wide model, 256 rows"), ("1", "wide model, 1 row")):  # each case
        print(f"{what:<24}: float32 {t[k + ' f32']:7.3f} ms, int8 {t[k + ' int8']:7.3f} ms "
              f"(speedup {t[k + ' f32'] / t[k + ' int8']:.2f}x)")
        out[k] = (t[k + " f32"], t[k + " int8"])                                      # for the figure
    return out                                                                        # for the figure


def plot_results(ar, ptq, f32, nb, qat, base, ft, sp):  # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))                                   # 2 x 2 panels
    a = ax[0, 0]                                                                      # panel 1: error by width
    a.plot(BITS, [ar[b][0] for b in BITS], "o-", color="#c44e52", label="one scale")  # per tensor
    a.plot(BITS, [ar[b][1] for b in BITS], "s-", color="#4a7bb7", label="one scale per column")  # per column
    a.set_yscale("log"); a.invert_xaxis(); a.set_xlabel("bits per weight"); a.set_ylabel("relative error")  # axes
    a.legend(fontsize=9); a.set_title("1. First weight matrix: error by bit width", fontsize=10)  # title
    a = ax[0, 1]                                                                      # panel 2: validation log loss
    a.plot(BITS, [ptq[(b, False)][0] for b in BITS], "o-", color="#c44e52", label="quantized after training, one scale")  # per tensor
    a.plot(BITS, [ptq[(b, True)][0] for b in BITS], "s-", color="#4a7bb7", label="quantized after training, per column")  # per column
    q = sorted(qat)                                                                   # 2, 3, 4 bits
    a.plot(q, [qat[b][1] for b in q], "^--", color="#8172b2", label="fine-tuned, then quantized")  # control
    a.plot(q, [qat[b][2] for b in q], "D-", color="#55a868", label="quantization-aware training")  # QAT
    a.axhline(base, color="#555555", ls=":", lw=1.2, label=f"float32, trained ({base:.4f})")  # float
    a.axhline(ft, color="#55a868", ls=":", lw=1.2, label=f"float32, fine-tuned ({ft:.4f})")  # fine-tuned
    a.invert_xaxis(); a.set_xlabel("bits per weight"); a.set_ylabel("validation log loss (mean of 3)")  # axes
    a.set_ylim(0.31, max(ptq[(2, False)][0], 0.5) + 0.02); a.legend(fontsize=8, loc="upper left")  # range
    a.set_title("2 and 4. Accuracy: post-training against quantization-aware", fontsize=10)  # title
    a = ax[1, 0]                                                                      # panel 3: size
    v = [ptq[(b, True)][3] for b in BITS]                                             # bytes per width
    a.bar([str(b) for b in BITS], v, color="#4a7bb7"); a.axhline(nb, color="#c44e52", ls="--", lw=1)  # bars; float32 line
    a.text(4.4, nb * 0.93, f"float32 {nb:,} bytes", ha="right", va="top", fontsize=8.5, color="#c44e52")  # its label
    for i, t in enumerate(v):                                                         # each bar
        a.text(i, t + 300, f"{int(t):,}\n({nb / t:.1f}x)", ha="center", fontsize=8)  # its value
    a.set_ylim(0, nb * 1.12); a.set_xlabel("bits per weight (per column)"); a.set_ylabel("bytes")  # axes
    a.set_title("2. Size of the Adult network (scales and biases in float32)", fontsize=10)  # title
    a = ax[1, 1]                                                                      # panel 4: speed
    keys = [k for k in ("adult", "256", "1") if k in sp]                              # PyTorch ran?
    lab = {"adult": "PyTorch\nAdult network\n6,032 rows", "256": "PyTorch\nwide model\n256 rows", "1": "PyTorch\nwide model\n1 row"}  # bar labels
    names = ["numpy\n256 x 1,024\n@ 1,024 x 1,024"] + [lab[k] for k in keys]          # bar labels
    val = [sp["numpy"][0] / sp["numpy"][1]] + [sp[k][0] / sp[k][1] for k in keys]    # speedups (float32 time / int8 time)
    a.bar(range(len(val)), val, color=["#c44e52"] + ["#4a7bb7"] * len(keys))          # bars
    for i, t in enumerate(val):                                                       # each bar
        a.text(i, t * 1.12, f"{t:.2f}x", ha="center", fontsize=8.5)                   # its value
    a.axhline(1, color="#555555", lw=1); a.set_yscale("log"); a.set_ylim(min(val) / 3, max(val) * 3)  # 1 = same speed
    a.set_xticks(range(len(val))); a.set_xticklabels(names, fontsize=8)               # labels
    a.set_ylabel("int8 speedup over float32 (log scale)")                             # axis
    a.set_title("5. Speed on this CPU: int8 against float32", fontsize=10)            # title
    fig.suptitle("Day 186: quantization of the Adult network", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "quantization_results.png"), dpi=130); plt.close(fig)  # saved


def draw_diagram():                                     # one integer layer
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 2.6, 2.2, 1.3, "input\nfloat32", "#dbe8f5")                              # the input
    box(3.0, 2.6, 2.6, 1.3, "quantize\nq = round(x / s) + z\n0 .. 255", "#fff1cc")    # activation quantization
    box(6.2, 2.6, 2.8, 1.3, "integer matmul\n(q - z) x int8 weights\nsums in int32", "#f5dbdb")  # integer product
    box(9.6, 2.6, 2.4, 1.3, "rescale\nsum * s * s_w + bias\n(float)", "#fff1cc")      # back to real values
    box(12.4, 2.6, 1.4, 1.3, "ReLU", "#e3f1dc")                                       # activation
    box(3.0, 0.4, 2.6, 1.3, "calibration rows\n-> each layer's\ninput range -> s, z", "#e3f1dc")  # calibration
    box(6.2, 0.4, 2.8, 1.3, "weights, once:\nint8 + one scale\nper column (s_w)", "#dbe8f5")  # weight quantization
    box(9.6, 0.4, 2.4, 1.3, "next layer\n(quantize again)", "#dbe8f5")                # the next layer
    arrow(2.4, 3.25, 3.0, 3.25); arrow(5.6, 3.25, 6.2, 3.25); arrow(9.0, 3.25, 9.6, 3.25); arrow(12.0, 3.25, 12.4, 3.25)  # top row
    arrow(4.3, 1.7, 4.3, 2.6); arrow(7.6, 1.7, 7.6, 2.6); arrow(13.1, 2.6, 12.0, 1.05)  # into the row, and on
    ax.set_title("Day 186: one layer in integers -- int8 weights, uint8 activations, int32 sums", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "quantization_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    D, nets = setup()                                                                 # data and three trained networks
    ar = demo_array(D, nets)                                                          # section 1
    ptq, f32, nb = demo_ptq(D, nets)                                                  # section 2
    demo_integer(D, nets)                                                             # section 3
    qat, base, ft = demo_qat(D, nets)                                                 # section 4
    sp = demo_torch(D, nets)                                                          # section 5
    plot_results(ar, ptq, f32, nb, qat, base, ft, sp); draw_diagram()                 # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
