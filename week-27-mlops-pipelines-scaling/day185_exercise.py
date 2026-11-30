"""
Day 185 Exercise -- Mixed Precision

The fourth of Week 27's parts for Day 188's build: 16-bit formats emulated
on a CPU, by rounding every result to the format, and the pieces of mixed
precision training.

    to_bf16(x)                         float32 rounded to the nearest bfloat16, ties to even
    round_to(x, fmt)                   x rounded to "fp32", "fp16" or "bf16", stored as float32
    from_bits(h, fmt), format_info(fmt)   a bit pattern's value; a format's spacing and range
    forward_lp(net, X, acts, fmt)      Day 126's forward with every result rounded to fmt
    backward_lp(net, A, acts, dout, fmt)   Day 126's backward with every result rounded to fmt
    LossScaler(scale, grow_every)      dynamic loss scaling: .unscale(grads) halves the scale on overflow
    train_lp(D, fmt, master, lr, seed, scaler)   one training run; master=True keeps float32 weights

Built on Day 126's network and Day 170's SGD and log loss, imported through
Day 184's exercise. Checked by hand: bfloat16's ties to even, the limits of
float16 and bfloat16 from their bits, float16's overflow at 65,520, a loss
scaler that skips an overflowing step, and a small update that a 16-bit
weight loses and a float32 master weight keeps.
"""
import os                                              # os: this file's folder
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where that output goes
import sys                                             # sys: path, to import Day 184

import numpy as np                                     # numpy: every array operation below is built on this

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this week's folder: Day 184's exercise
with contextlib.redirect_stdout(io.StringIO()):         # Day 184's exercise prints its checks when imported
    import day184_exercise as d184                      # Day 184: flatten; it imports Days 170 and 126
d170, d126 = d184.d170, d184.d126                       # Day 170: SGD, log loss; Day 126: the network

SIZES = [87, 64, 32, 1]                                 # Day 184's network
ACTS = ["relu", "relu", "linear"]                       # each layer's activation
BATCH, EPOCHS = 128, 10                                 # rows per step; passes over the fitting rows
LAYOUT = {"fp32": (8, 23), "fp16": (5, 10), "bf16": (8, 7)}  # exponent bits and fraction bits of each format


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


def hand_check():                                       # small cases worked out on paper
    x = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8, 1 + 2 ** -8 + 2 ** -20], np.float32)  # two exact ties and one just above
    print(f"to_bf16 of 1 + 2^-8, 1 + 3 x 2^-8, 1 + 2^-8 + 2^-20: {to_bf16(x).tolist()} "
          f"(by hand: ties go to the even neighbour, 1.0 and 1.015625; just above a tie rounds up, 1.0078125)")
    for f in ("fp16", "bf16"):                                                        # both 16-bit formats
        i = format_info(f)                                                            # limits from the bits
        print(f"{f}: spacing above 1 {i['eps']}, largest {i['largest']}, smallest normal {i['normal']:.6g}, "
              f"smallest {i['tiny']:.6g}")
    print("  (by hand fp16: 2^-10 = 0.0009765625, 65504, 2^-14 = 6.10352e-05, 2^-24 = 5.96046e-08; "
          "bf16: 2^-7 = 0.0078125, about 3.39e+38, 2^-126 = 1.17549e-38, 2^-133 = 9.18355e-41)")
    print(f"fp16 of 65,519 and 65,520: {round_to(np.array([65519.0, 65520.0]), 'fp16').tolist()} "
          f"(by hand 65504, then a tie between 65504 and 65536 goes to the even 65536, which is too large: inf)")
    sc = LossScaler(scale=8.0, grow_every=2)                                          # a small scale that grows every 2 good steps
    bad = sc.unscale([(np.array([np.inf], np.float32), np.array([1.0], np.float32))])  # an overflowing step
    good = sc.unscale([(np.array([8.0], np.float32), np.array([4.0], np.float32))])   # a good one, at scale 4
    sc.unscale([(np.array([8.0], np.float32), np.array([4.0], np.float32))])          # a second good one: the scale doubles
    print(f"loss scaler from 8: overflow -> {bad} (skipped {sc.skipped}, scale 4); next step's gradients "
          f"{[g.tolist() for g in good[0]]} (by hand 8 / 4 = 2 and 4 / 4 = 1); after 2 good steps scale {sc.scale} (by hand 8)")
    w = np.array([1.0], np.float32); step = np.float32(1e-4)                          # a weight of 1 and a step of 0.0001
    print(f"w = 1 minus 0.0001: stored in fp16 {round_to(w - step, 'fp16').tolist()}, in bf16 "
          f"{round_to(w - step, 'bf16').tolist()}, in a float32 master {(w - step).tolist()} "
          f"(by hand: fp16's spacing just below 1 is 2^-11 = 0.000488, so a step of 0.0001 rounds back to 1)")
    net = d126.init_net([4, 3, 1], 0); X = np.random.RandomState(0).randn(5, 4).astype(np.float32)  # a tiny network
    a32 = forward_lp(net, X, ["relu", "linear"], "fp32")[-1]; ref = d126.forward(net, X, ["relu", "linear"])[-1]  # fp32 both ways
    a16 = forward_lp(net, X, ["relu", "linear"], "fp16")[-1]                          # and in fp16
    print(f"forward_lp in fp32 equals Day 126's forward: {np.array_equal(a32, ref)}; in fp16 the outputs move by "
          f"{np.abs(a16 - ref).max():.1e} (about fp16's spacing times their size, {np.abs(ref).max():.2f})")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
