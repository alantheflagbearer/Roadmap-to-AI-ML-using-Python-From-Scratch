"""
Day 198 Exercise -- A Vision Transformer, Layer by Layer

The third of Week 29's parts for Day 202's build: the transformer half of
a vision transformer, as layers that fit Day 136's Net and Day 126's Adam.

    LayerNorm(d)                    Day 78's layer norm as a layer
    MHSA(d, heads, rng)             multi-head self-attention, forward and backward (keeps its attention map)
    GELU()                          the smooth ReLU that ViT uses in its MLP
    Residual(layers)                x + f(x): with LayerNorm first, a pre-norm block
    PostBlock(d, heads, mlp, rng)   Day 78's post-norm encoder block, as a layer (for comparison)
    ClsToken(d, rng), TakeCls()     a learned extra token in front; its output read at the end
    vit(seed, p, d, depth, heads, mlp, img, cin, classes, pool, norm)   the whole network

Built on Day 197's patch embedding and positions, Day 78's split, merge
and layer norm (Week 12), and Day 136's layers. Checked by hand: the
attention layer against Day 78's attention function, every gradient of a
tiny ViT against finite differences (pre-norm with a class token, and
post-norm with mean pooling), and attention rows that sum to 1.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Day 197's part lives here
sys.path.insert(0, os.path.join(HERE, "..", "week-12-the-transformer"))  # Week 12's parts
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day78_exercise as d78                        # Day 78: attention, split, merge, layer_norm, encoder_block (and backward)
    import day197_exercise as d197                      # Day 197: PatchEmbed, PosEmbed, TokenDense, MeanPool; Day 189 and Day 136 inside
d189 = d197.d189                                        # Day 189's parts (ce, train, predict)
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged
F32 = np.float32                                        # every weight is float32, as in Weeks 20-28


class LayerNorm:                                        # Day 78's layer norm as a layer: each token to mean 0, spread 1, then g and b
    def __init__(self, d):                              # d: numbers per token
        self.g, self.b = np.ones(d, F32), np.zeros(d, F32)                           # start as 'no change'

    def params(self):                                                                 # the (g, b) pair
        return [(self.g, self.b)]                                                         # scale and shift

    def forward(self, X):                                                             # Day 78's function
        Y, self.c = d78.layer_norm(X, self.g, self.b); return Y                       # output, and its cache

    def backward(self, d):                                                            # Day 78's backward
        dx, dg, db = d78.layer_norm_backward(d, self.g, self.c); self.grads = [(dg, db)]  # gradients for g and b
        return dx                                                                     # and for the input


class MHSA:                                             # multi-head self-attention: (m, N, d) -> (m, N, d)
    def __init__(self, d, heads, rng):                  # d numbers per token, split across `heads` heads
        s = np.sqrt(1.0 / d); self.h = heads                                          # weight scale; head count
        self.Wq, self.Wk, self.Wv, self.Wo = ((rng.randn(d, d) * s).astype(F32) for _ in range(4))  # Day 74's four projections, no biases

    def params(self):                                                                 # Adam steps pairs, so the four matrices go as two pairs
        return [(self.Wq, self.Wk), (self.Wv, self.Wo)]                                   # four matrices as two pairs

    def forward(self, X):                                                             # Day 75's attention per head, written with matmul
        h = self.h; Q, K, V = (d78.split(X @ W, h) for W in (self.Wq, self.Wk, self.Wv))  # projections, cut into heads: (m * h, N, d / h)
        S = Q @ K.transpose(0, 2, 1) / Q.shape[-1] ** 0.5                             # every query against every key, scaled (a Python float keeps float32)
        A = np.exp(S - S.max(-1, keepdims=True)); A /= A.sum(-1, keepdims=True)      # softmax over the keys
        Z = d78.merge(A @ V, h); self.c = (X, Q, K, V, A, Z); self.A = A              # heads side by side; cache; the map, for pictures
        return Z @ self.Wo                                                            # the output projection

    def backward(self, dY):                                                           # Day 78's attention backward, with matmul
        X, Q, K, V, A, Z = self.c; h = self.h; f = lambda T: T.reshape(-1, T.shape[-1])  # cache; every token as one row
        gWo = f(Z).T @ f(dY)                                                          # the output projection
        dZh = d78.split(dY @ self.Wo.T, h)                                            # back into the heads
        dA = dZh @ V.transpose(0, 2, 1); dV = A.transpose(0, 2, 1) @ dZh              # Z = A V
        dS = A * (dA - (A * dA).sum(-1, keepdims=True)) / Q.shape[-1] ** 0.5          # through the softmax and the scaling
        dQ, dK, dV = d78.merge(dS @ K, h), d78.merge(dS.transpose(0, 2, 1) @ Q, h), d78.merge(dV, h)  # S = Q K^T; heads side by side
        self.grads = [(f(X).T @ f(dQ), f(X).T @ f(dK)), (f(X).T @ f(dV), gWo)]        # the four weight gradients, in params' order
        return dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T                       # the input reaches all three projections


class GELU:                                             # x * Phi(x), with the tanh approximation ViT's code uses
    def params(self):                                                                 # nothing to learn
        return []                                                                         # nothing to learn

    def forward(self, X):                                                             # smooth: small negative values pass a little
        self.X = X; self.t = np.tanh(0.7978845608 * (X + 0.044715 * X * X * X))          # sqrt(2 / pi) = 0.7978845608
        return 0.5 * X * (1 + self.t)                                                 # the gate times the input

    def backward(self, d):                                                            # the product rule on 0.5 x (1 + t)
        X, t = self.X, self.t                                                         # cache
        return d * (0.5 * (1 + t) + 0.5 * X * (1 - t * t) * 0.7978845608 * (1 + 3 * 0.044715 * X * X))  # derivative


class Residual:                                         # x + f(x) for a short stack of layers f
    def __init__(self, layers):                         # e.g. [LayerNorm, MHSA]: a pre-norm attention block
        self.layers = layers                                                          # the branch

    def params(self):                                                                 # every pair of the branch, in order
        return [pr for L in self.layers for pr in L.params()]                             # every pair of the branch, in order

    def forward(self, X):                                                             # the branch, then the skip
        Y = X                                                                         # start from the input
        for L in self.layers:                                                         # through the branch
            Y = L.forward(Y)                                                              # through each layer in turn
        return X + Y                                                                  # add the input back

    def backward(self, d):                                                            # the gradient reaches the input twice
        g = d                                                                         # through the branch
        for L in reversed(self.layers):                                                   # backwards: last layer first
            g = L.backward(g)                                                             # the gradient through each layer
        self.grads = [gr for L in self.layers if L.params() for gr in L.grads]        # the branch's gradients, in params' order
        return d + g                                                                  # the skip, plus the branch


class PostBlock:                                        # Day 78's post-norm encoder block (ReLU MLP) as a layer
    def __init__(self, d, heads, mlp, rng):             # same sizes as a pre-norm block
        s = lambda a, b: (rng.randn(a, b) * np.sqrt(1.0 / a)).astype(F32)            # a weight matrix
        self.h = heads; self.P = dict(Wq=s(d, d), Wk=s(d, d), Wv=s(d, d), Wo=s(d, d), g1=np.ones(d, F32), b1=np.zeros(d, F32),  # attention, first norm
                                      W1=s(d, mlp), c1=np.zeros(mlp, F32), W2=s(mlp, d), c2=np.zeros(d, F32), g2=np.ones(d, F32), b2=np.zeros(d, F32))  # MLP, second norm
        self.keys = (("Wq", "Wk"), ("Wv", "Wo"), ("g1", "b1"), ("W1", "c1"), ("W2", "c2"), ("g2", "b2"))  # the six pairs

    def params(self):                                                                 # the same arrays as self.P
        return [(self.P[a], self.P[b]) for a, b in self.keys]                             # Day 78's weights, as pairs

    def forward(self, X):                                                             # Day 78's encoder_block, no padding
        Y, self.c = d78.encoder_block(X, self.P, self.h, np.ones(X.shape[:2], bool)); return Y  # output and cache

    def backward(self, d):                                                            # Day 78's encoder_block_backward
        dx, g = d78.encoder_block_backward(d, self.P, self.h, self.c)                # input and weight gradients
        self.grads = [(g[a], g[b]) for a, b in self.keys]; return dx                  # in params' order


class ClsToken:                                         # one learned token put in front of the patches: (m, N, d) -> (m, N + 1, d)
    def __init__(self, d, rng):                         # small random start, as ViT
        self.c = (rng.randn(1, 1, d) * 0.02).astype(F32); self.z = np.zeros(1, F32)   # the token; a zero standing in for a bias

    def params(self):                                                                 # the pair
        return [(self.c, self.z)]                                                         # the class token, with its zero stand-in

    def forward(self, X):                                                             # the same token for every image
        return np.concatenate([np.repeat(self.c, len(X), 0), X], 1)                   # in front

    def backward(self, d):                                                            # the token's gradient, summed over the batch
        self.grads = [(d[:, :1].sum(0, keepdims=True), np.zeros(1, F32))]; return d[:, 1:]  # the patches get the rest


class TakeCls:                                          # read the output at the class token's place: (m, N + 1, d) -> (m, d)
    def params(self):                                                                 # nothing to learn
        return []                                                                         # nothing to learn

    def forward(self, X):                                                             # the first token
        self.shape = X.shape; return X[:, 0]                                          # its vector

    def backward(self, d):                                                            # only the first place gets a gradient
        g = np.zeros(self.shape, d.dtype); g[:, 0] = d; return g                      # zeros elsewhere


def vit(seed, p=4, d=64, depth=4, heads=4, mlp=128, img=28, cin=1, classes=10, pool="cls", norm="pre"):  # a vision transformer
    r = np.random.RandomState(seed); n = (img // p) ** 2 + (pool == "cls")            # its own weights; tokens (with the class token)
    L = [d197.PatchEmbed(p, cin, d, r)] + ([ClsToken(d, r)] if pool == "cls" else []) + [d197.PosEmbed(n, d, r)]  # tokens and positions
    for _ in range(depth):                                                            # the blocks
        if norm == "pre":                                                             # ViT's order: norm inside the branch
            L += [Residual([LayerNorm(d), MHSA(d, heads, r)]),                                       # attention
                  Residual([LayerNorm(d), d197.TokenDense(d, mlp, r), GELU(), d197.TokenDense(mlp, d, r)])]  # MLP
        else:                                                                         # the original Transformer's order (Day 78)
            L += [PostBlock(d, heads, mlp, r)]                                        # norm after each addition
    L += ([LayerNorm(d)] if norm == "pre" else []) + [TakeCls() if pool == "cls" else d197.MeanPool(), Dense(d, classes, r)]  # final norm, read out, scores
    return Net(L)                                                                     # one network


def as_f64(net):                                        # the same network with float64 weights (for finite differences)
    def cast(o):                                        # one object's float32 arrays -> float64 copies
        d = o if isinstance(o, dict) else vars(o)                                     # a weight dict, or the object's own attributes
        for k, v in list(d.items()):                                                  # each attribute
            if isinstance(v, np.ndarray) and v.dtype == F32:                          # a float32 array
                d[k] = v.astype(np.float64)                                           # replaced
    for L in net.layers:                                                              # every layer
        cast(L)                                                                       # its own arrays
        for sub in getattr(L, "layers", []):                                          # a Residual's branch
            cast(sub)                                                                     # the branch layer's arrays
        if isinstance(getattr(L, "P", None), dict):                                   # a PostBlock's weight dict
            cast(L.P)                                                                     # its weight dict
    net.net = [pr for L in net.layers for pr in L.params()]                           # the pairs again
    return net                                                                        # same layers, float64


def grad_gap(net, X, y, per=4):                         # largest relative gap between backprop and finite differences
    loss = lambda: d189.ce(net.forward(X), y)[0]                                      # the batch's loss
    _, dL = d189.ce(net.forward(X), y); g, _ = net.backward(dL); worst = 0.0         # analytic gradients
    for pr, gr in zip(net.net, g):                                                    # every pair
        for A, G in zip(pr, gr):                                                      # both arrays of the pair
            for i in list(np.ndindex(A.shape))[:per]:                                 # the first few entries
                o = A[i]; A[i] = o + 1e-6; up = loss(); A[i] = o - 1e-6; dn = loss(); A[i] = o  # nudged up and down
                num = (up - dn) / 2e-6; worst = max(worst, abs(num - G[i]) / max(1e-7, abs(num) + abs(G[i])))  # relative gap
    return worst                                                                      # the worst entry


def hand_check():                                       # small cases worked out on paper
    rng = np.random.RandomState(0); X = rng.randn(2, 5, 8); att = MHSA(8, 2, np.random.RandomState(1))  # 2 sequences of 5 tokens of 8
    Y = att.forward(X)                                                                # the layer
    Q, K, V = (d78.split(X @ W, 2) for W in (att.Wq, att.Wk, att.Wv)); Z, _ = d78.attention(Q, K, V, True)  # Day 78's function
    print(f"attention layer against Day 78's attention function: largest gap {np.abs(Y - d78.merge(Z, 2) @ att.Wo).max():.1e} (should be tiny); "
          f"attention rows sum to 1: {bool(np.allclose(att.A.sum(-1), 1))}")
    Xs = rng.rand(3, 1, 8, 8); ys = np.array([0, 1, 2])                               # three 8 x 8 images
    for pool, norm in (("cls", "pre"), ("mean", "post")):                             # both kinds of network
        net = as_f64(vit(0, p=4, d=8, depth=2, heads=2, mlp=12, img=8, classes=3, pool=pool, norm=norm))  # tiny, float64
        print(f"tiny ViT ({norm}-norm, {pool} pooling, 2 blocks, 4 patches): largest relative gradient gap {grad_gap(net, Xs, ys):.1e} (should be tiny)")


if __name__ == "__main__":  # the hand checks
    hand_check()                                                                      # print them
