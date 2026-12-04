"""
Day 197 Exercise -- Patches, Patch Embeddings and Positions

The second of Week 29's parts for Day 202's build: the first stage of a
vision transformer. An image is cut into p x p patches, each patch is
turned into one vector (a token) by a shared matrix, and a position vector
is added so that the model knows where each patch came from.

    patchify(X, p), unpatchify(T, p, C, H, W)   image <-> patches in reading order
    PatchEmbed(p, cin, d, rng, first)   each patch times one shared matrix: (m, C, H, W) -> (m, N, d)
    PosEmbed(n, d, rng)                 a learned vector added at each position
    FixedPos(table)                     a fixed table added at each position (no learning)
    sincos_2d(h, w, d)                  that fixed table: sines and cosines of the row and of the column
    TokenDense(a, b, rng)               Day 136's Dense, applied to every token
    MeanPool()                          the average token: (m, N, d) -> (m, d)
    patch_net(seed, p, d, hidden, pos)  patches -> positions -> a small MLP on each token -> mean -> 10 scores
    shuffle_patches(X, p, perm)         the same image with its patches moved around

Built on Day 136's layers and Day 189's FastConv (Week 28). Checked by
hand: patches of a 4 x 4 image and the round trip, a patch embedding
against a convolution with the same weights, every gradient of a tiny
patch_net against finite differences, mean pooling's indifference to
order, and the fixed table's first rows.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-28-computer-vision-beyond-classification"))  # Week 28's parts
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv, ce, and Days 126 and 136
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged


def patchify(X, p):                                     # (m, C, H, W) -> (m, N, C * p * p): patches in reading order
    m, C, H, W = X.shape; h, w = H // p, W // p                                       # sizes; patches down and across
    return X.reshape(m, C, h, p, w, p).transpose(0, 2, 4, 1, 3, 5).reshape(m, h * w, C * p * p)  # each patch flattened (channel, row, column)


def unpatchify(T, p, C, H, W):                          # the inverse: (m, N, C * p * p) -> (m, C, H, W)
    m = len(T); h, w = H // p, W // p                                                 # sizes
    return T.reshape(m, h, w, C, p, p).transpose(0, 3, 1, 4, 2, 5).reshape(m, C, H, W)  # patches back in place


class PatchEmbed:                                       # each p x p patch times one shared matrix: (m, C, H, W) -> (m, N, d)
    def __init__(self, p, cin, d, rng, first=True):     # first: the input is the image, so no input gradient is needed
        self.p, self.first = p, first                                                 # patch side; skip dX?
        self.W = (rng.randn(cin * p * p, d) * np.sqrt(2.0 / (cin * p * p))).astype(np.float32)  # Day 136's Dense initialisation
        self.b = np.zeros(d, np.float32)                                              # bias

    def params(self):                                                                 # the (W, b) pair Adam updates
        return [(self.W, self.b)]                                                         # its one (W, b) pair

    def forward(self, X):                                                             # image -> tokens
        self.shape = X.shape; self.T = patchify(X, self.p)                            # kept for the backward pass
        return self.T @ self.W + self.b                                               # one matrix product for every patch of every image

    def backward(self, d):                                                            # d: (m, N, d), already averaged over the batch
        f = d.reshape(-1, d.shape[-1]); t = self.T.reshape(-1, self.T.shape[-1])      # every token as one row
        self.grads = [(t.T @ f, f.sum(0))]                                            # dW and db
        return None if self.first else unpatchify(d @ self.W.T, self.p, *self.shape[1:])  # dX, if anything below needs it


class PosEmbed:                                         # a learned vector added at each position: (m, N, d) -> (m, N, d)
    def __init__(self, n, d, rng, scale=0.02):          # n positions; small random start, as ViT
        self.P = (rng.randn(n, d) * scale).astype(np.float32)                         # one row per position
        self.z = np.zeros(1, np.float32)                                              # Adam updates (W, b) pairs; positions have no bias, so a zero stands in

    def params(self):                                                                 # the pair
        return [(self.P, self.z)]                                                         # the table, with its zero stand-in

    def forward(self, X):                                                             # add the table to every image's tokens
        return X + self.P                                                             # broadcast over the batch

    def backward(self, d):                                                            # each position's gradient, summed over the batch
        self.grads = [(d.sum(0), np.zeros(1, np.float32))]                            # dP, and nothing for the stand-in
        return d                                                                      # addition passes the gradient through


class FixedPos:                                         # a fixed table added at each position: nothing to learn
    def __init__(self, table):                          # (n, d)
        self.P = table                                                                # kept

    def params(self):                                                                 # nothing to learn
        return []                                                                         # nothing to learn

    def forward(self, X):                                                             # add it
        return X + self.P                                                             # broadcast over the batch

    def backward(self, d):                                                            # unchanged
        return d                                                                      # passed through


def sincos_2d(h, w, d):                                 # fixed positions for an h x w grid: d/2 numbers code the row, d/2 the column
    def one(pos, dd):                                   # sines and cosines of one coordinate at dd/2 frequencies each
        om = 1.0 / 10000 ** (np.arange(dd // 2) / (dd / 2)); a = pos[:, None] * om    # each position times each frequency
        return np.concatenate([np.sin(a), np.cos(a)], 1)                             # (n, dd)
    r, c = np.divmod(np.arange(h * w), w)                                             # each position's row and column (reading order)
    return np.concatenate([one(r, d // 2), one(c, d // 2)], 1).astype(np.float32)    # (h * w, d)


class TokenDense(Dense):                                # Day 136's Dense on every token: (m, N, a) -> (m, N, b)
    def backward(self, d):                                                            # forward is Dense's own (matmul broadcasts)
        a, b = self.W.shape                                                           # sizes
        self.grads = [(self.X.reshape(-1, a).T @ d.reshape(-1, b), d.reshape(-1, b).sum(0))]  # every token is one row
        return d @ self.W.T                                                           # the input's gradient


class MeanPool:                                         # the average token: (m, N, d) -> (m, d)
    def params(self):                                                                 # nothing to learn
        return []                                                                         # nothing to learn

    def forward(self, X):                                                             # mean over the tokens
        self.n = X.shape[1]; return X.mean(1)                                         # how many; their mean

    def backward(self, d):                                                            # each token gets an equal share
        return np.repeat(d[:, None] / self.n, self.n, 1)                              # (m, N, d)


def patch_net(seed, p=4, d=64, hidden=128, pos="learned", img=28, cin=1, classes=10):  # a 'bag of patches' classifier
    r = np.random.RandomState(seed); n = (img // p) ** 2                              # its own weights; how many patches
    P = {"learned": [PosEmbed(n, d, r)], "fixed": [FixedPos(sincos_2d(img // p, img // p, d))], "none": []}[pos]  # where-information, or none
    return Net([PatchEmbed(p, cin, d, r)] + P + [Act("relu"), TokenDense(d, hidden, r), Act("relu"),  # tokens, positions, then
                                                 TokenDense(hidden, d, r), Act("relu"), MeanPool(), Dense(d, classes, r)])  # a small MLP per token, mean, scores


def shuffle_patches(X, p, perm):                        # move the patches: place k gets patch perm[k]
    m, C, H, W = X.shape                                                              # sizes
    return unpatchify(patchify(X, p)[:, perm], p, C, H, W)                            # cut, reorder, reassemble


def hand_check():                                       # small cases worked out on paper
    X = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4); T = patchify(X, 2)      # pixels 0..15 in reading order
    print(f"4 x 4 image of 0..15 in 2 x 2 patches: {T[0].astype(int).tolist()} "
          f"(by hand [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]); round trip exact: {bool((unpatchify(T, 2, 1, 4, 4) == X).all())}")
    rng = np.random.RandomState(0); X = rng.rand(3, 2, 8, 8).astype(np.float32)      # 3 two-channel 8 x 8 images
    pe = PatchEmbed(4, 2, 5, np.random.RandomState(1)); cv = d189.FastConv(2, 5, 4, 4, 0, np.random.RandomState(1))  # same shapes
    cv.W[...] = pe.W.T.reshape(5, 2, 4, 4); cv.b[...] = pe.b                          # the convolution given the embedding's weights
    gap = np.abs(pe.forward(X) - cv.forward(X).reshape(3, 5, 4).transpose(0, 2, 1)).max()  # tokens against the convolution's 2 x 2 map
    print(f"patch embedding against a 4 x 4 convolution with stride 4 and the same weights: largest gap {gap:.1e} (should be tiny)")
    net = patch_net(0, p=4, d=6, hidden=7, pos="learned", img=8)                      # a tiny network: 8 x 8 images, 4 patches
    for L in net.layers:                                                              # its weights in float64, so finite differences are exact enough
        for k, v in list(vars(L).items()):                                            # every array the layer holds
            if isinstance(v, np.ndarray) and v.dtype == np.float32:                   # a float32 weight
                setattr(L, k, v.astype(np.float64))                                   # replaced by a float64 copy
    net.net = [pr for L in net.layers for pr in L.params()]                           # the (W, b) pairs again, now the float64 arrays
    Xs = rng.rand(4, 1, 8, 8); ys = np.array([1, 2, 3, 4])                            # four images and their digits
    loss = lambda: d189.ce(net.forward(Xs), ys)[0]                                    # the loss of the batch
    _, dL = d189.ce(net.forward(Xs), ys); g, _ = net.backward(dL)                     # analytic gradients
    worst = 0.0                                                                       # largest relative gap
    for (Wt, bt), (gW, gb) in zip(net.net, g):                                        # every weight pair
        for A, G in ((Wt, gW), (bt, gb)):                                             # weights and biases
            for i in list(np.ndindex(A.shape))[:6]:                                   # the first few entries
                o = A[i]; A[i] = o + 1e-6; up = loss(); A[i] = o - 1e-6; dn = loss(); A[i] = o  # nudged up and down
                num = (up - dn) / 2e-6; worst = max(worst, abs(num - G[i]) / max(1e-8, abs(num) + abs(G[i])))  # relative gap
    print(f"tiny patch_net (8 x 8 images, 4 patches, learned positions): largest relative gradient gap {worst:.1e} (should be tiny)")
    mp = MeanPool(); A = rng.randn(2, 5, 3); perm = np.array([4, 2, 0, 1, 3])         # five tokens, reordered
    print(f"mean pooling of 5 tokens, reordered: largest change {np.abs(mp.forward(A) - mp.forward(A[:, perm])).max():.1e} (by hand 0: a mean ignores order)")
    S = sincos_2d(2, 2, 8)                                                            # a 2 x 2 grid, 8 numbers per position
    print(f"fixed table, position (0, 0): {S[0].round(3).tolist()} (by hand sin 0 = 0, cos 0 = 1: [0, 0, 1, 1, 0, 0, 1, 1])")


if __name__ == "__main__":  # the hand checks
    hand_check()                                                                      # print them
