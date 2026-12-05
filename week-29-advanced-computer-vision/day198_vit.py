"""
Day 198: A Vision Transformer from Scratch

Day 197 turned a picture into a sequence of patch tokens with positions,
and a 'bag of patches' read each token on its own. A vision transformer
(ViT) lets every token look at every other token through self-attention
(Weeks 11-12), block after block, and reads the answer from a class token
that collects what it needs from the patches.

  1. the network: what each part learns, and a gradient check of the whole
     pipeline
  2. the junction dataset (Days 42-48): counting the arms of a junction in
     30 x 30 colour images, against Day 47's two CNNs, and with ten times
     more training images
  3. MNIST: pre-norm (ViT) against post-norm (Day 78's block), the class
     token against the mean of the tokens, and Day 197's bag of patches
  4. where the class token looks: attention on the arms (both junction
     ViTs) and on the ink
  5. how far each layer looks: mean attention distance

Settings are chosen on validation images (junction: a new seed; MNIST:
validation digits 0-4,999, A) and reported on test images (junction: Day
47's test set) and on MNIST validation digits 5,000-9,999 (R). MNIST's
test digits are not used today.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import copy                                            # copy: deepcopy, to keep the best pass
import io                                              # io: StringIO, where imported output goes
import re                                              # re: to read Day 47's and Day 197's printed results
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 196-197 live here
sys.path.insert(0, os.path.join(HERE, "..", "week-12-the-transformer"))  # Week 12's parts
sys.path.insert(0, os.path.join(HERE, "..", "week-07-cnns-i-and-ii"))   # Day 47's junction dataset
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day78_exercise as d78                        # Day 78: split, merge, layer_norm, encoder_block (and backward)
    import day196_exercise as d196                      # Day 196: evaluate
    import day197_exercise as d197                      # Day 197: PatchEmbed, PosEmbed, TokenDense, MeanPool, patch_net
    import day47_lenet5_style_cnn as d47                # Day 47: make_junction_dataset_rgb
d189 = d197.d189                                        # Day 189's parts (ce, train, predict, split_digits)
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged
F32 = np.float32                                        # every weight is float32, as in Weeks 20-28

J_P, J_D, J_DEPTH, J_HEADS, J_MLP = 5, 32, 2, 2, 64     # junction ViT: 6 x 6 patches of 5 x 5, 32 numbers per token, 2 blocks
J_LRS, J_EPOCHS, J_BATCH = (3e-4, 1e-3, 3e-3), 300, 32  # junction: step sizes tried on validation; passes; images per step
J_BIG = 500                                             # images per class in the bigger junction training set (2,000)
M_P, M_D, M_DEPTH, M_HEADS, M_MLP = 4, 64, 4, 4, 128    # MNIST ViT: 7 x 7 patches of 4 x 4, 64 numbers per token, 4 blocks
M_N, M_EPOCHS, M_LR, M_BATCH = 10000, 15, 1e-3, 64      # MNIST: training digits, passes, step size, images per step (as Day 197)


# =============================================================================
# THE PARTS (copied unchanged into day198_exercise.py)
# =============================================================================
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


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def n_params(net):                                      # how many numbers a network learns (the stand-in zeros excluded)
    return int(sum(W.size + (b.size if b.size > 1 else 0) for W, b in net.net))      # every weight and bias


def acc(net, X, y):                                     # share of right answers
    return float((d189.predict(net, X).argmax(1) == y).mean())                        # in batches


def best_pass(net, X, y, epochs, lr, batch, Xv, yv):    # train; keep the pass that scores best on the validation images
    best = dict(a=-1.0, net=None, ep=0)                                               # the best so far
    def watch(n):                                       # after every pass
        a = acc(n, Xv, yv)                                                            # validation accuracy
        if a > best["a"]:                                                             # better than any pass before
            best.update(a=a, net=copy.deepcopy(n), ep=len(hist) + 1)                  # a frozen copy, and which pass
        hist.append(a); return a                                                      # the trajectory
    hist = []; t0 = time.time()                                                       # trajectory; start
    d189.train(net, X, lambda out, idx: d189.ce(out, y[idx]), epochs, lr, batch, 0, watch)  # Day 189's loop
    return best, hist, time.time() - t0                                               # the best pass, every pass, the time


def demo_network():                                     # section 1
    head("1. The network: what each part learns, and a gradient check")              # banner
    net = vit(0, M_P, M_D, M_DEPTH, M_HEADS, M_MLP)                                   # the MNIST ViT
    names = {"PatchEmbed": "patch embedding", "ClsToken": "class token", "PosEmbed": "positions", "Residual": "block branch",  # readable names for the layer types
             "LayerNorm": "final norm", "Dense": "output layer"}                      # readable names
    count = {}                                                                        # numbers learned per kind of part
    for L in net.layers:                                                              # each layer
        k = type(L).__name__; k = names.get(k, k)                                     # its kind
        if k == "block branch":                                                       # attention or MLP?
            k = "attention blocks" if any(isinstance(s, MHSA) for s in L.layers) else "MLP blocks"  # a Residual holds attention or an MLP
        count[k] = count.get(k, 0) + sum(W.size + (b.size if b.size > 1 else 0) for W, b in L.params())  # its numbers
    print(f"MNIST ViT: patch {M_P}, {M_D} numbers per token, {M_DEPTH} blocks of {M_HEADS} heads, MLP width {M_MLP}: "
          f"{(28 // M_P) ** 2} patch tokens + 1 class token")
    for k, v in count.items():                                                        # the table
        print(f"  {k:18s}: {v:7,d} numbers")
    print(f"  {'total':18s}: {n_params(net):7,d} numbers (Day 196's CNN: {n_params(d196.digit_cnn(0)):,})")
    rng = np.random.RandomState(0); Xs = rng.rand(3, 1, 28, 28); ys = np.array([0, 1, 2])  # three random images
    g = grad_gap(as_f64(vit(1, M_P, 16, 2, 2, 24)), Xs, ys)                           # the same pipeline, narrower, in float64
    print(f"gradient check, a narrower ViT on 28 x 28 images (16 numbers per token, 2 blocks): largest relative gap {g:.1e}")


def junction(n_per_class, seed):                        # Day 47's generator, unchanged, as float32
    X, y = d47.make_junction_dataset_rgb(n_per_class=n_per_class, size=30, arm=8, noise=0.4, channel_noise=0.15, center_jitter=2, seed=seed)  # Day 47's settings
    return X.astype(F32), y                                                           # (n, 3, 30, 30) and 0-3 (1-4 arms)


def day47_result():                                     # Day 47's printed test accuracies, read from its run output
    t = open(os.path.join(HERE, "..", "week-07-cnns-i-and-ii", "day47_run_output.txt"), encoding="utf-8").read()  # its file
    return {k: float(re.search(k + r" +\d+ +[0-9.]+ +([0-9.]+)", t).group(1)) for k in ("LeNet5Style", "TwoBlockConvNetRGB")}  # test_acc column


def demo_junction():                                    # section 2
    head("2. The junction dataset: how many arms? (Day 47's images)")                  # banner
    Xtr, ytr = junction(50, 42); Xte, yte = junction(20, 999); Xva, yva = junction(25, 7)  # Day 47's training and test sets; a new validation set
    print(f"training {len(ytr)} (Day 47's seed 42), validation {len(yva)} (new seed 7), test {len(yte)} (Day 47's seed 999); images {Xtr.shape[1:]}")
    res = {}                                                                          # step size -> (best, hist, time)
    for lr in J_LRS:                                                                  # each step size
        net = vit(0, J_P, J_D, J_DEPTH, J_HEADS, J_MLP, img=30, cin=3, classes=4)    # a fresh ViT
        res[lr] = best_pass(net, Xtr, ytr, J_EPOCHS, lr, J_BATCH, Xva, yva)           # trained
        b, h, t = res[lr]                                                             # its results
        print(f"step size {lr:g}: best validation accuracy {b['a']:.3f} at pass {b['ep']}; after the last pass {h[-1]:.3f}; {t:.0f} s")
    lr = max(J_LRS, key=lambda k: res[k][0]["a"]); best = res[lr][0]                  # chosen on validation
    j = vit(0, J_P, J_D, J_DEPTH, J_HEADS, J_MLP, img=30, cin=3, classes=4)           # for the count
    print(f"chosen on validation: step size {lr:g}, pass {best['ep']}; {n_params(j):,} numbers learned")
    tr_a, te_a = acc(best["net"], Xtr, ytr), acc(best["net"], Xte, yte)               # training and test accuracy
    d47r = day47_result()                                                             # Day 47's two CNNs
    print(f"ViT, {len(ytr)} training images: training accuracy {tr_a:.4f}, test accuracy {te_a:.4f} ({int(round(te_a * len(yte)))} of {len(yte)})")
    print(f"Day 47 (its run output): LeNet5Style test accuracy {d47r['LeNet5Style']:.4f}, TwoBlockConvNetRGB {d47r['TwoBlockConvNetRGB']:.4f} "
          f"(on these same {len(yte)} test images; one image is 1/{len(yte)} = {1 / len(yte):.4f})")
    Xbig, ybig = junction(J_BIG, 43)                                                  # ten times more training images, a new seed
    bb, hb, tb = best_pass(vit(0, J_P, J_D, J_DEPTH, J_HEADS, J_MLP, img=30, cin=3, classes=4), Xbig, ybig, J_EPOCHS // 10, lr, J_BATCH, Xva, yva)  # the same number of steps
    big_a = acc(bb["net"], Xte, yte)                                                  # its test accuracy
    print(f"ViT, {len(ybig):,} training images (seed 43), {J_EPOCHS // 10} passes (the same number of steps): best validation {bb['a']:.3f} "
          f"at pass {bb['ep']}; test accuracy {big_a:.4f} ({int(round(big_a * len(yte)))} of {len(yte)}); {tb:.0f} s")
    return best["net"], bb["net"], (Xte, yte), dict(small=te_a, big=big_a, d47=d47r, hist={k: v[1] for k, v in res.items()}, lr=lr)  # for sections 4-5 and the figure


def demo_mnist():                                       # section 3
    head(f"3. MNIST: {M_N:,} digits, {M_EPOCHS} passes, step size {M_LR:g} (as Day 197)")  # banner
    tr, va, _ = d189.split_digits()                                                   # MNIST's test digits stay untouched
    X = tr[0][:M_N].reshape(-1, 1, 28, 28); y = tr[1][:M_N]                           # training digits
    V = va[0].reshape(-1, 1, 28, 28); XA, yA, XR, yR = V[:5000], va[1][:5000], V[5000:], va[1][5000:]  # A and R
    nets, out = {}, {}                                                                # trained networks; results
    for name, kw in (("pre-norm, class token", dict(pool="cls", norm="pre")), ("post-norm (Day 78), class token", dict(pool="cls", norm="post")),  # three versions of the ViT
                     ("pre-norm, mean of tokens", dict(pool="mean", norm="pre"))):      # three variants
        net = vit(0, M_P, M_D, M_DEPTH, M_HEADS, M_MLP, **kw)                         # a fresh ViT
        best, hist, t = best_pass(net, X, y, M_EPOCHS, M_LR, M_BATCH, XA, yA)         # trained; best pass on A
        r = d196.evaluate(best["net"], XR, yR); nets[name] = best["net"]; out[name] = (r, hist)  # reported on R
        print(f"{name:32s}: accuracy on R {r['acc']:.4f}, NLL {r['nll']:.3f} (best pass on A: {best['ep']}); {t:.0f} s ({t / M_EPOCHS:.1f} s a pass)")
        print(f"{'':32s}  accuracy on A after each pass: " + " ".join(f"{a:.3f}" for a in hist))
    t = open(os.path.join(HERE, "day197_run_output.txt"), encoding="utf-8").read()    # Day 197's printed results
    bag = float(re.search(r"positions learned +: accuracy on R ([0-9.]+)", t).group(1))  # its bag of patches with learned positions
    print(f"Day 197's bag of patches (learned positions, same digits, passes and step size; its run output): accuracy on R {bag:.4f}")
    return nets, out, bag, (XR, yR)                                                   # for sections 4-5 and the figure


def cls_attention(net, X):                              # the last block's attention from the class token to each patch, averaged over heads
    net.forward(X)                                                                    # one pass fills every MHSA's map
    att = [s for L in net.layers if isinstance(L, Residual) for s in L.layers if isinstance(s, MHSA)]  # the attention layers, in order
    A = att[-1].A; h = att[-1].h                                                      # the last one: (m * h, N + 1, N + 1)
    return A.reshape(len(X), h, A.shape[1], A.shape[2])[:, :, 0, 1:].mean(1), att     # class token's row, patches only; all layers


def demo_where(jnets, jtest, mnets, mR):                # section 4
    head("4. Where the class token looks (last block, heads averaged)")               # banner
    Xte, yte = jtest                                                                  # junction test images
    ink = d197.patchify(Xte.mean(1, keepdims=True), J_P).max(2) > 1.5                 # patches holding arm pixels (arms add 2.0; noise spread 0.4)
    print(f"junction test images: patches holding arm pixels {ink.mean():.3f} of all")  # the share attention would give them if it were even
    for name, jnet in jnets.items():                                                  # the ViT trained on 200 images, then on 2,000
        a, _ = cls_attention(jnet, Xte)                                               # the class token's attention on each patch
        print(f"  ViT trained on {name}: class-token attention on them {(a * ink).sum(1).mean():.3f}")  # the share of attention on arms
    XR, yR = mR; net = mnets["pre-norm, class token"]; a2, _ = cls_attention(net, XR[:1000])  # 1,000 R digits
    ink2 = d197.patchify(XR[:1000], M_P).max(2) > 0.5                                 # patches holding ink
    print(f"MNIST R digits (1,000): patches holding ink {ink2.mean():.3f} of all; class-token attention on them {(a2 * ink2).sum(1).mean():.3f}")
    return cls_attention(jnets["2,000 images"], Xte)[0], a2                          # the 2,000-image ViT's map, for the figure


def mean_distance(att, w, has_cls=True):                # per layer: average distance (in patches) from each patch query to what it attends
    r, c = np.divmod(np.arange(w * w), w); D = np.sqrt((r[:, None] - r) ** 2 + (c[:, None] - c) ** 2)  # distance between patch places
    out = []                                                                          # one number per layer
    for L in att:                                                                     # each attention layer
        A = L.A[:, 1:, 1:] if has_cls else L.A                                        # patch-to-patch weights only
        A = A / A.sum(-1, keepdims=True)                                              # renormalised without the class token
        out.append(float((A * D).sum(-1).mean()))                                     # expected distance, averaged
    return out                                                                        # first layer to last


def uniform_distance(w):                                # the mean distance if every patch attended equally to every patch
    r, c = np.divmod(np.arange(w * w), w)                                             # each place's row and column
    return float(np.sqrt((r[:, None] - r) ** 2 + (c[:, None] - c) ** 2).mean())      # average over all pairs


def demo_distance(jnets, jtest, mnets, mR):             # section 5
    head("5. How far each layer looks: mean attention distance (patches)")           # banner
    _, att = cls_attention(mnets["pre-norm, class token"], mR[0][:1000])              # MNIST R digits
    dm = mean_distance(att, 28 // M_P)                                                # per layer
    print("MNIST ViT, layers 1-4: " + ", ".join(f"{x:.2f}" for x in dm) + f" (7 x 7 grid; uniform attention would give {uniform_distance(7):.2f})")
    for name, jnet in jnets.items():                                                  # both junction ViTs
        _, att = cls_attention(jnet, jtest[0])                                        # junction test images
        dj = mean_distance(att, 30 // J_P)                                            # per layer
        print(f"junction ViT ({name}), layers 1-2: " + ", ".join(f"{x:.2f}" for x in dj) + f" (6 x 6 grid; uniform {uniform_distance(6):.2f})")
    untrained = vit(0, M_P, M_D, M_DEPTH, M_HEADS, M_MLP); _, att = cls_attention(untrained, mR[0][:1000])  # before any training
    du = mean_distance(att, 28 // M_P)                                                # per layer
    print("MNIST ViT before training, layers 1-4: " + ", ".join(f"{x:.2f}" for x in du))
    return dm, du                                                                     # for the figure


def plot_results(jt, jinfo, a_j, mout, bag, a_m, mR, dm, du):  # eight panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))                                   # 2 x 4 panels
    Xte, yte = jt                                                                     # junction test images
    for a, k in zip(ax[0, :2], (int(np.flatnonzero(yte == 1)[0]), int(np.flatnonzero(yte == 3)[0]))):  # a 2-arm and a 4-arm junction
        im = Xte[k].transpose(1, 2, 0); a.imshow((im - im.min()) / (im.max() - im.min()))  # the colour image, rescaled to [0, 1]
        a.imshow(np.kron(a_j[k].reshape(6, 6), np.ones((J_P, J_P))), cmap="hot", alpha=0.45)  # class-token attention, one square per patch
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"{1 if yte[k] == 1 else 2}. {yte[k] + 1} arms: where the class token looks (ViT, 2,000 images)", fontsize=9)  # axes and title
    a = ax[0, 2]                                                                      # panel 3: junction validation trajectories
    for lr, col in zip(J_LRS, ("#9aa9c8", "#4a7bb7", "#c44e52")):                     # each step size
        a.plot(range(1, J_EPOCHS + 1), jinfo["hist"][lr], color=col, lw=1, label=f"step size {lr:g}")  # validation accuracy per pass
    a.set_xlabel("pass over the 200 training images"); a.set_ylabel("validation accuracy"); a.legend(fontsize=8)  # axes and title
    a.set_title("3. Junction ViT: choosing the step size", fontsize=10)               # title
    a = ax[0, 3]                                                                      # panel 4: junction test accuracy
    names = ["Day 47\nLeNet5-\nStyle", "Day 47\nTwoBlock-\nConvNetRGB", "ViT\n200 images", "ViT\n2,000 images"]  # the four
    vals = [jinfo["d47"]["LeNet5Style"], jinfo["d47"]["TwoBlockConvNetRGB"], jinfo["small"], jinfo["big"]]  # their test accuracies
    a.bar(range(4), vals, color=["#bbbbbb", "#bbbbbb", "#4a7bb7", "#2a4f87"]); a.set_xticks(range(4)); a.set_xticklabels(names, fontsize=8)  # the bars
    a.set_ylim(0, 1); a.set_ylabel(f"test accuracy ({len(yte)} images)"); a.set_title("4. Junction: test accuracy", fontsize=10)  # axes and title
    for i, v in enumerate(vals):                                                      # the value on each bar
        a.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)                          # the value on its bar
    a = ax[1, 0]                                                                      # panel 5: MNIST trajectories
    for (name, (r, hist)), col in zip(mout.items(), ("#4a7bb7", "#c44e52", "#55a868")):  # each variant
        a.plot(range(1, M_EPOCHS + 1), hist, "o-", ms=3, color=col, label=name)       # accuracy on A per pass
    a.axhline(bag, color="#999999", ls="--", label="Day 197 bag of patches (R)")       # reference
    a.set_xlabel("pass"); a.set_ylabel("accuracy on A"); a.legend(fontsize=7.5); a.set_title("5. MNIST: three ViT variants", fontsize=10)  # axes and title
    XR = mR[0]                                                                        # MNIST R digits
    for a, k, t in ((ax[1, 1], 0, "6."), (ax[1, 2], 1, "7.")):                        # two digits with the class token's attention
        a.imshow(1 - XR[k, 0], cmap="gray", vmin=0, vmax=1); a.imshow(np.kron(a_m[k].reshape(7, 7), np.ones((M_P, M_P))), cmap="hot", alpha=0.45)  # the digit, with the attention laid over it
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"{t} MNIST digit: where the class token looks", fontsize=10)  # axes and title
    a = ax[1, 3]                                                                      # panel 8: attention distance
    a.plot(range(1, len(dm) + 1), dm, "o-", color="#4a7bb7", label="trained"); a.plot(range(1, len(du) + 1), du, "o--", color="#999999", label="before training")  # the lines
    a.set_xticks(range(1, len(dm) + 1)); a.set_xlabel("layer"); a.set_ylabel("mean attention distance (patches)"); a.legend(fontsize=8)  # axes and title
    a.set_title("8. How far each layer looks (MNIST)", fontsize=10)                   # title
    fig.suptitle("Day 198: a vision transformer from scratch, on the junction dataset and on MNIST", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "vit_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the whole network
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.8)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.0, h=1.2):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=8.8)                      # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.2, 2.4, "patch tokens\n+ positions\n(Day 197)", "#e3f1dc", w=1.9)           # input
    box(3.3, 2.4, "class token\nin front", "#e3f1dc", w=1.6)                          # class token
    ax.add_patch(plt.Rectangle((4.55, 0.75), 5.6, 3.3, fc="none", ec="#555555", ls="--"))  # one block, repeated
    box(5.7, 2.4, "LayerNorm\n-> attention\n(every token\nreads every token)", "#dbe8f5", w=1.9, h=1.6)  # attention branch
    box(8.7, 2.4, "LayerNorm\n-> MLP (GELU)\non each token", "#fff1cc", w=1.9, h=1.6)  # MLP branch
    ax.text(7.35, 4.3, "one pre-norm block, repeated (x 4 on MNIST, x 2 on junctions)", ha="center", fontsize=9)  # label
    box(11.2, 2.4, "final norm;\nread the class\ntoken", "#f5dbdb", w=1.7)            # readout
    box(13.1, 2.4, "scores\n(10 digits or\n4 arm counts)", "#e8dff5", w=1.6)           # output
    arrow((2.15, 2.4), (2.5, 2.4)); arrow((4.1, 2.4), (4.75, 2.4)); arrow((6.65, 2.4), (7.75, 2.4)); arrow((9.65, 2.4), (10.35, 2.4)); arrow((12.05, 2.4), (12.3, 2.4))  # flow
    ax.annotate("", (6.4, 1.45), (5.0, 1.45), arrowprops=dict(arrowstyle="->", lw=1, color="#777777", connectionstyle="arc3,rad=0.5"))  # skip around attention
    ax.annotate("", (9.4, 1.45), (8.0, 1.45), arrowprops=dict(arrowstyle="->", lw=1, color="#777777", connectionstyle="arc3,rad=0.5"))  # skip around the MLP
    ax.text(7.35, 0.95, "+ x: each branch's input is added back (Residual)", ha="center", fontsize=8.5, color="#555555")  # the skips
    ax.set_title("Day 198: a vision transformer", fontsize=11)                         # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "vit_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    demo_network()                                                                    # section 1
    jsmall, jbig, jt, jinfo = demo_junction()                                         # section 2
    jnets = {"200 images": jsmall, "2,000 images": jbig}                              # both junction ViTs, for sections 4-5
    mnets, mout, bag, mR = demo_mnist()                                               # section 3
    a_j, a_m = demo_where(jnets, jt, mnets, mR)                                       # section 4
    dm, du = demo_distance(jnets, jt, mnets, mR)                                      # section 5
    plot_results(jt, jinfo, a_j, mout, bag, a_m, mR, dm, du); draw_diagram()          # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
