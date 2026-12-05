"""
Day 199 Exercise -- Measuring a CNN against a ViT

The fourth of Week 29's parts for Day 202's build: what is needed to
compare two kinds of network fairly, beyond their accuracy.

    n_params(net)                   how many numbers a network learns
    macs(net, X)                    multiply-adds per image, layer by layer (convolutions, dense layers, patches, attention)
    translate(X, dy, dx)            every image moved dy pixels down and dx right, with zeros coming in
    consistency(net, X, dy, dx)     share of images whose predicted class stays the same after the move
    time_per_image(net, X, reps)    seconds per image for a forward pass (the median of reps runs)

Built on Days 196-198 (this week) and Day 189's layers (Week 28).
Checked by hand: the multiply-adds of a one-layer convolution, a dense
layer, a patch embedding and one attention layer, and a translation of a
single pixel.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 196-198 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day198_exercise as d198                      # Day 198: the ViT layers; Day 197 and Day 189 inside
d197, d189 = d198.d197, d198.d189                       # Day 197's patch layers; Day 189's FastConv and predict
Dense, Net = d189.Dense, d189.Net                       # Day 136's layers, unchanged


def n_params(net):                                      # how many numbers a network learns (one-number stand-ins excluded)
    return int(sum(W.size + (b.size if b.size > 1 else 0) for W, b in net.net))      # every weight and bias


def macs(net, X):                                       # multiply-adds per image for one forward pass of X[:1]
    def count(L, A):                                    # one layer's multiply-adds, given its input A; returns (count, output)
        Y = L.forward(A)                                                              # run it, to know the shapes
        if isinstance(L, d189.FastConv):                                              # rows of patches times the kernel matrix
            return L.cache[2].size * len(L.W), Y                                      # (positions x C k k) x Cout
        if isinstance(L, d197.PatchEmbed):                                            # tokens times the embedding matrix
            return L.T.size * L.W.shape[1], Y                                         # (N x C p p) x d
        if isinstance(L, Dense):                                                      # Dense and TokenDense: rows times the matrix
            return A.size * L.W.shape[1], Y                                           # (rows x a) x b
        if isinstance(L, d198.MHSA):                                                  # four projections, plus scores and mixing
            n, d = A.shape[1], A.shape[2]                                             # tokens, numbers per token
            return 4 * n * d * d + 2 * n * n * d, Y                                   # Q, K, V, O; Q K^T; A V
        if isinstance(L, d198.PostBlock):                                             # Day 78's block: attention and its MLP
            n, d = A.shape[1], A.shape[2]; mlp = L.P["W1"].shape[1]                   # sizes
            return 4 * n * d * d + 2 * n * n * d + 2 * n * d * mlp, Y                 # attention, then two MLP layers
        if isinstance(L, d198.Residual):                                              # its branch, layer by layer
            total, B = 0, A                                                           # nothing yet
            for s in L.layers:                                                        # each layer of the branch
                c, B = count(s, B); total += c                                        # its count
            return total, Y                                                           # the branch's total
        return 0, Y                                                                   # norms, activations, pooling: not counted
    total, A = 0, X[:1]                                                               # one image
    for L in net.layers:                                                              # each layer in turn
        c, A = count(L, A); total += c                                                # its multiply-adds
    return int(total)                                                                 # per image


def translate(X, dy, dx):                               # every image moved dy down and dx right; zeros come in at the edges
    out = np.zeros_like(X); H, W = X.shape[-2:]                                       # an empty canvas
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))  # rows to copy from and to
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))  # columns to copy from and to
    out[..., yd, xd] = X[..., ys, xs]                                                 # the moved picture
    return out                                                                        # same shape


def consistency(net, X, dy, dx):                        # share of images whose predicted class survives the move
    a = d189.predict(net, X).argmax(1); b = d189.predict(net, translate(X, dy, dx)).argmax(1)  # before and after
    return float((a == b).mean())                                                     # the share unchanged


def time_per_image(net, X, reps=5):                     # median seconds per image of a forward pass over X
    ts = []                                                                           # one timing per repeat
    for _ in range(reps):                                                             # several, as timings swing here
        t0 = time.perf_counter(); d189.predict(net, X); ts.append((time.perf_counter() - t0) / len(X))  # per image
    return float(np.median(ts))                                                       # the median


def hand_check():                                       # small cases worked out on paper
    r = np.random.RandomState(0); X = r.rand(1, 1, 8, 8).astype(np.float32)          # one 8 x 8 image
    conv = Net([d189.FastConv(1, 3, 2, 2, 0, r, True)])                               # 3 filters of 2 x 2, stride 2: a 4 x 4 output
    print(f"convolution 1 -> 3 channels, 2 x 2 kernel, stride 2, on 8 x 8: {macs(conv, X)} multiply-adds (by hand 16 positions x 4 x 3 = 192)")
    dense = Net([d189.Act((-1, 64)), Dense(64, 10, r)])                               # flatten, then 64 -> 10
    print(f"dense 64 -> 10: {macs(dense, X)} multiply-adds (by hand 640)")
    pe = Net([d197.PatchEmbed(4, 1, 5, r)])                                           # 4 patches of 16 pixels -> 5 numbers each
    print(f"patch embedding, 4 x 4 patches of an 8 x 8 image -> 5 numbers: {macs(pe, X)} multiply-adds (by hand 4 x 16 x 5 = 320)")
    att = Net([d197.PatchEmbed(4, 1, 6, r), d198.MHSA(6, 2, r)])                      # 4 tokens of 6, then attention
    print(f"... then one attention layer on 4 tokens of 6: {macs(att, X) - 4 * 16 * 6} multiply-adds (by hand 4 x 4 x 6 x 6 + 2 x 4 x 4 x 6 = 768)")
    Z = np.zeros((1, 1, 5, 5)); Z[0, 0, 1, 1] = 1                                     # one bright pixel at (1, 1)
    print(f"translate down 2, left 1: the pixel moves to {tuple(int(v) for v in np.argwhere(translate(Z, 2, -1)[0, 0])[0])} (by hand (3, 0)); "
          f"right 4 pushes it off: {int(translate(Z, 0, 4).sum())} pixels left (by hand 0)")


if __name__ == "__main__":  # the hand checks
    hand_check()                                                                      # print them
