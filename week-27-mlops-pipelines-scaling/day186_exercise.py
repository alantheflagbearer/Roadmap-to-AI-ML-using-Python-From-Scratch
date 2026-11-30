"""
Day 186 Exercise -- Quantization

The fifth of Week 27's parts for Day 188's build: weights and activations
stored as small integers with a float scale, integer inference, and training
through the rounding.

    qparams(lo, hi, bits, symmetric)     scale and zero point for a range
    quantize(x, scale, zp, bits, symmetric), dequantize(q, scale, zp)
    quantize_net(net, bits, per_channel) every weight matrix as integers + scale(s)
    dq_net(qnet)                         back to Day 126's float network
    pack_bits(q, bits), unpack_bits(buf, bits, shape), net_bytes(qnet)   real packed bytes
    calibrate(net, X, acts, pct)         each layer's input range from calibration rows
    forward_int(qnet, X, acts, ranges, acc_dtype)   uint8 activations x int8 weights, integer sums
    train_qat(D, net, bits, lr, epochs, seed, aware)   fine-tuning through quantized weights

Built on Day 126's network and Day 170's log loss, imported through Day 185's
exercise. Checked by hand: a scale and zero point, quantizing and clipping,
4-bit packing to the exact bytes, one integer dot product, 2-bit levels, and
a quantization-aware step that moves the float weights but not the integers.
"""
import os                                              # os: this file's folder
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where that output goes
import sys                                             # sys: path, to import Day 185

import numpy as np                                     # numpy: every array operation below is built on this

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this week's folder: Day 185's exercise
with contextlib.redirect_stdout(io.StringIO()):         # Day 185's exercise imports Day 184's, which prints its checks
    import day185_exercise as d185                      # Day 185: the network sizes; it imports Days 184, 170 and 126
d170, d126 = d185.d170, d185.d126                       # Day 170: log loss; Day 126: the network

SIZES, ACTS, BATCH = d185.SIZES, d185.ACTS, d185.BATCH  # Day 185's network and batch size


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


def hand_check():                                       # small cases worked out on paper
    s, z = qparams(-1.0, 2.0, 8, False); s2, _ = qparams(-1.0, 2.0, 8, True)          # the range [-1, 2] in 8 bits, both ways
    print(f"[-1, 2] in 8 bits: asymmetric scale {float(s):.7f}, zero point {int(z)} (by hand 3 / 255 = 0.0117647 and "
          f"round(1 / 0.0117647) = 85); symmetric scale {float(s2):.7f} (by hand 2 / 127 = 0.0157480)")
    x = np.array([-1.0, 0.0, 0.25, 2.0, 3.0], np.float32); q = quantize(x, s, z, 8, False)  # five values, one beyond the range
    print(f"quantized {x.tolist()}: {q.tolist()} (by hand 0, 85, 21 + 85 = 106, 170 + 85 = 255, and 3 clipped to 255); "
          f"back: {[round(float(v), 5) for v in dequantize(q, s, z)]} (0.25 -> 21 x 0.0117647 = 0.24706)")
    buf = pack_bits(np.array([-7, 0, 7]), 4)                                          # three 4-bit numbers
    print(f"4-bit pack of [-7, 0, 7]: bytes {list(buf)} (by hand shifted by 8: 1, 8, 15 = 0001 1000 1111, padded: "
          f"00011000 = 24, 11110000 = 240); unpacked {unpack_bits(buf, 4, (3,)).tolist()}")
    W = np.array([[1.27], [-1.27], [0.64]], np.float32)                               # one output column
    qn = quantize_net([(W, np.zeros(1, np.float32))], 8, True)                        # its 8-bit version
    out, accs = forward_int(qn, np.array([[0.0, 1.0, 2.0]], np.float32), ["linear"], [(0.0, 2.55)])  # one row, range [0, 2.55]
    print(f"one dot product: weights as {qn[0]['q'][:, 0].tolist()} (scale 0.01), inputs as [0, 100, 200] (scale 0.01); "
          f"integer sum {int(accs[0][0, 0])} (by hand 0 - 12,700 + 12,800 = 100), result {float(out[0, 0]):.4f} "
          f"(by hand 100 x 0.01 x 0.01 = 0.01; in float 0 - 1.27 + 1.28 = 0.01)")
    W2 = np.array([[0.9, -0.2], [-0.3, 0.6], [0.2, 0.1]], np.float32)                 # two columns
    q2 = quantize_net([(W2, np.zeros(2, np.float32))], 2, True)[0]                    # 2 bits per column: levels -1, 0, 1
    print(f"2 bits per column: scales {[round(float(v), 4) for v in q2['s']]} (by hand 0.9 and 0.6); integers "
          f"{q2['q'].T.tolist()} (by hand column 1: 0.9 / 0.9 = 1, -0.3 / 0.9 = -0.33 -> 0, 0.2 / 0.9 = 0.22 -> 0; "
          f"column 2: -0.33 -> 0, 1, 0.17 -> 0)")
    rng = np.random.RandomState(0); net = d126.init_net([4, 3, 1], 0)                 # a tiny network
    D = dict(Xf=rng.randn(16, 4).astype(np.float32), yf=(rng.rand(16) > 0.5).astype(np.float32))  # 16 random rows
    new = train_qat(D, net, 2, 0.01, 1, 0, batch=16)                                  # one quantization-aware step
    moved = sum(int((W != V).sum()) for (W, _), (V, _) in zip(net, new))              # float weights that changed
    qmoved = sum(int((a["q"] != b["q"]).sum()) for a, b in zip(quantize_net(net, 2, True), quantize_net(new, 2, True)))  # integers
    print(f"one 2-bit aware step at learning rate 0.01: float weights changed {moved} of 15, their 2-bit integers {qmoved} "
          f"(small steps pile up in the float copy until one crosses a rounding boundary)")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
