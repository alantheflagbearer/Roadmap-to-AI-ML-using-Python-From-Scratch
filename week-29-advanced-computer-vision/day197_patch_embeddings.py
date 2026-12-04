"""
Day 197: Vision Transformer Intuition -- An Image as a Sequence of Patches

A transformer reads a sequence of tokens (Weeks 11-14). To read a picture,
a vision transformer (ViT) cuts it into p x p patches, turns each patch
into one vector with a shared matrix (the patch embedding), and adds a
position vector, so that the sequence still knows where each patch was.
Today is that first stage only; Day 198 adds attention.

  1. patches and tokens: how the patch size sets the sequence length and
     the cost of attention
  2. a patch embedding is a convolution whose kernel and stride are both p
  3. a 'bag of patches' classifier (a small MLP on each token, then the
     mean) with no positions, fixed sine-cosine positions, or learned
     positions
  4. the shuffle tests: patches moved around inside each test digit, and a
     fixed scramble of the patch order used for training AND testing,
     against Day 196's CNN
  5. what learned positions learn: does the 2-D grid appear on its own?
  6. the patch size: 2, 4, 7 or 14 pixels

Reported on validation digits 5,000-9,999 (R); trajectories on validation
digits 0-4,999 (A). MNIST's test digits are not used today.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Day 196's part lives here
sys.path.insert(0, os.path.join(HERE, "..", "week-28-computer-vision-beyond-classification"))  # Week 28's parts
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv, ce, train, predict, split_digits; Days 126 and 136
    import day196_exercise as d196                      # Day 196: digit_cnn and evaluate
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged

N_TRAIN, EPOCHS, LR, BATCH = 10000, 15, 1e-3, 64        # training digits, passes, Adam's step, images per step
P, D, HIDDEN = 4, 64, 128                               # patch side, token size, the token MLP's width
POS_KINDS = ("none", "fixed", "learned")                # no positions; fixed sine-cosine; learned
SIZES = (2, 4, 7, 14)                                   # patch sides tried in section 6 (they divide 28)
SCRAMBLE_SEED = 5                                       # the fixed scramble of section 4


# =============================================================================
# THE PARTS (copied unchanged into day197_exercise.py)
# =============================================================================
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


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def setup():                                            # the digits used today
    tr, va, _ = d189.split_digits()                                                   # MNIST's test digits stay untouched
    X = tr[0][:N_TRAIN].reshape(-1, 1, 28, 28); y = tr[1][:N_TRAIN]                   # training digits as (n, 1, 28, 28)
    V = va[0].reshape(-1, 1, 28, 28); w = va[1]                                       # validation digits
    return X, y, V[:5000], w[:5000], V[5000:], w[5000:]                               # training; A (trajectories); R (report)


def fit(net, X, y, XA, yA):                             # train with plain cross-entropy; accuracy on A after every pass; the time
    t0 = time.time()                                                                  # start
    hist = d189.train(net, X, lambda out, idx: d189.ce(out, y[idx]), EPOCHS, LR, BATCH, 0, lambda n: d196.evaluate(n, XA, yA)["acc"])  # Day 189's loop
    return hist, time.time() - t0                                                     # trajectory and seconds


def n_params(net):                                      # how many numbers a network learns (the stand-in zeros excluded)
    return int(sum(W.size + (b.size if b.size > 1 else 0) for W, b in net.net))      # every weight and bias


def demo_tokens(X):                                     # section 1
    head("1. Patches and tokens: one 28 x 28 digit, cut four ways")                   # banner
    for p in SIZES:                                                                   # each patch side
        n = (28 // p) ** 2                                                            # tokens per image
        print(f"patch {p:2d} x {p:<2d}: {n:3d} tokens of {p * p:3d} pixels; attention compares {n * n:6,d} pairs per layer; "
              f"a {D}-number embedding learns {p * p * D + D:6,d} numbers")
    T = patchify(X[:100], P)                                                          # 100 digits as tokens
    print(f"100 digits at patch {P}: tokens {T.shape}; back to images exactly: {bool((unpatchify(T, P, 1, 28, 28) == X[:100]).all())}")
    blank = (T.max(2) < 0.1).mean()                                                   # tokens with almost no ink
    print(f"share of {P} x {P} patches with no ink (every pixel < 0.1): {blank:.3f}")  # MNIST digits sit in the middle


def demo_conv(X):                                       # section 2
    head("2. A patch embedding is a convolution with kernel = stride = patch side")    # banner
    pe = PatchEmbed(P, 1, D, np.random.RandomState(0)); cv = d189.FastConv(1, D, P, P, 0, np.random.RandomState(0))  # same shapes
    cv.W[...] = pe.W.T.reshape(D, 1, P, P); cv.b[...] = pe.b                          # the convolution given the embedding's weights
    a = pe.forward(X[:500]); b = cv.forward(X[:500])                                  # tokens; the convolution's 7 x 7 maps
    gap = np.abs(a - b.reshape(500, D, -1).transpose(0, 2, 1)).max()                  # token k against map position k
    print(f"500 digits: patch embedding (500, 49, {D}) against a {P} x {P} convolution with stride {P}, reshaped: largest gap {gap:.1e}")
    print(f"the convolution's output map is {b.shape[2]} x {b.shape[3]}: one {D}-number token per patch, read row by row")


def demo_positions(X, y, XA, yA, XR, yR):               # section 3
    head(f"3. A bag of patches: {N_TRAIN:,} digits, {EPOCHS} passes, patch {P}, three kinds of position")  # banner
    nets = {}                                                                         # kind -> trained network
    for kind in POS_KINDS:                                                            # each kind
        net = patch_net(0, P, D, HIDDEN, kind); hist, t = fit(net, X, y, XA, yA); nets[kind] = (net, hist)  # trained
        r = d196.evaluate(net, XR, yR)                                                # reported on R
        print(f"positions {kind:8s}: accuracy on R {r['acc']:.4f}, NLL {r['nll']:.3f}; {n_params(net):,} numbers learned; {t:.0f} s "
              f"({t / EPOCHS:.1f} s a pass)")
        print(f"{'':19s}accuracy on A after each pass: " + " ".join(f"{h:.3f}" for h in hist))
    return nets                                                                       # for sections 4 and 5


def demo_shuffle(X, y, XA, yA, XR, yR, nets):           # section 4
    head("4. The shuffle tests")                                                      # banner
    rng = np.random.RandomState(1); n = (28 // P) ** 2                                # draws; patches per digit
    Xs = np.stack([shuffle_patches(XR[i:i + 1], P, rng.permutation(n))[0] for i in range(len(XR))])  # every R digit, its own random order
    print("(a) each R digit's patches put in a random order, networks trained on ordinary digits:")
    for kind, (net, _) in nets.items():                                               # each kind of position
        L0, L1 = d189.predict(net, XR), d189.predict(net, Xs)                         # scores before and after
        print(f"  positions {kind:8s}: accuracy {(L0.argmax(1) == yR).mean():.4f} -> {(L1.argmax(1) == yR).mean():.4f}; "
              f"largest change in any score {np.abs(L0 - L1).max():.1e}")
    cnn = d196.digit_cnn(0); fit(cnn, X, y, XA, yA)                                   # Day 196's CNN on ordinary digits
    print(f"  Day 196's CNN       : accuracy {(d189.predict(cnn, XR).argmax(1) == yR).mean():.4f} -> {(d189.predict(cnn, Xs).argmax(1) == yR).mean():.4f}")
    perm = np.random.RandomState(SCRAMBLE_SEED).permutation(n)                        # one fixed scramble for everything
    S = lambda Z: shuffle_patches(Z, P, perm)                                         # scrambled the same way every time
    print(f"(b) one fixed scramble of the {n} patches, used for training AND testing (retrained from the same seeds):")
    out = {}                                                                          # results for the figure
    for name, make in (("learned positions", lambda: patch_net(0, P, D, HIDDEN, "learned")), ("Day 196's CNN", lambda: d196.digit_cnn(0))):  # a position-learning network and Day 196's CNN
        net = make(); hist, _ = fit(net, S(X), y, S(XA), yA)                          # trained on scrambled digits
        plain = nets["learned"][0] if name == "learned positions" else cnn            # the same model trained on ordinary digits
        a0, a1 = d196.evaluate(plain, XR, yR)["acc"], d196.evaluate(net, S(XR), yR)["acc"]  # ordinary against scrambled
        out[name] = (a0, a1, net)                                                     # kept
        print(f"  {name:18s}: ordinary digits {a0:.4f}; scrambled digits {a1:.4f} (difference {a1 - a0:+.4f})")
    return perm, out, Xs                                                              # for section 5 and the figure


def neighbour_gap(Pt, w):                               # mean cosine similarity of grid neighbours minus that of positions 3+ apart
    U = Pt / np.linalg.norm(Pt, axis=1, keepdims=True); S = U @ U.T                   # every pair's cosine similarity
    r, c = np.divmod(np.arange(len(Pt)), w); dist = np.abs(r[:, None] - r) + np.abs(c[:, None] - c)  # grid distance between positions
    return float(S[dist == 1].mean()), float(S[dist >= 3].mean()), S                 # neighbours; far apart; the matrix


def demo_learned(nets, perm, scr):                      # section 5
    head("5. What the learned positions learned")                                     # banner
    w = 28 // P                                                                       # grid width
    Pl = nets["learned"][0].layers[1].P                                               # the learned table, ordinary digits
    nb, far, S = neighbour_gap(Pl, w)                                                 # its similarities
    print(f"ordinary digits: cosine similarity of grid neighbours {nb:.3f}, of positions 3+ apart {far:.3f}")
    Pr = patch_net(0, P, D, HIDDEN, "learned").layers[1].P                            # the same seed's table before training
    nb0, far0, _ = neighbour_gap(Pr, w)                                               # at the start
    print(f"before training (random start): neighbours {nb0:.3f}, 3+ apart {far0:.3f}")
    Ps = scr["learned positions"][2].layers[1].P                                      # learned on scrambled digits
    Po = np.empty_like(Ps); Po[perm] = Ps                                             # row k belongs to original place perm[k]
    nbs, fars, _ = neighbour_gap(Ps, w); nbo, faro, So = neighbour_gap(Po, w)          # in scrambled order; in the digits' own layout
    print(f"scrambled digits, rows in the scrambled order: neighbours {nbs:.3f}, 3+ apart {fars:.3f}")
    print(f"scrambled digits, rows put back where their patches came from: neighbours {nbo:.3f}, 3+ apart {faro:.3f}")
    fx, ffar, Sf = neighbour_gap(sincos_2d(w, w, D), w)                               # the fixed table, for comparison
    print(f"fixed sine-cosine table: neighbours {fx:.3f}, 3+ apart {ffar:.3f}")
    return S, So, Sf                                                                  # for the figure


def demo_sizes(X, y, XA, yA, XR, yR, nets):             # section 6
    head("6. The patch size (learned positions)")                                     # banner
    out = {}                                                                          # p -> (accuracy, seconds a pass, tokens)
    for p in SIZES:                                                                   # each patch side
        if p == P:                                                                    # trained in section 3
            net, _ = nets["learned"]; t = None                                        # reused
        else:                                                                         # otherwise
            net = patch_net(0, p, D, HIDDEN, "learned"); _, t = fit(net, X, y, XA, yA)  # trained now
        r = d196.evaluate(net, XR, yR); out[p] = (r["acc"], t, (28 // p) ** 2)          # reported on R
        print(f"patch {p:2d}: {(28 // p) ** 2:3d} tokens, accuracy on R {r['acc']:.4f}, {n_params(net):,} numbers learned"
              + ("" if t is None else f", {t / EPOCHS:.1f} s a pass"))
    return out                                                                        # for the figure


def plot_results(X, Xs, nets, scr, sims, sizes):        # eight panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))                                   # 2 x 4 panels
    a = ax[0, 0]; x = X[0, 0]                                                         # panel 1: one digit cut into patches
    a.imshow(1 - x, cmap="gray", vmin=0, vmax=1)                                      # dark ink on white
    for k in range(0, 29, P):                                                         # the patch grid
        a.axhline(k - 0.5, color="#c44e52", lw=0.8); a.axvline(k - 0.5, color="#c44e52", lw=0.8)  # lines between patches
    a.set_xticks([]); a.set_yticks([]); a.set_title(f"1. One digit as 49 patches of {P} x {P}", fontsize=10)  # title
    a = ax[0, 1]; a.imshow(1 - Xs[0, 0], cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])  # panel 2: shuffled
    a.set_title("2. The same patches, shuffled (section 4a)", fontsize=10)           # title
    a = ax[0, 2]                                                                      # panel 3: accuracy on A per pass
    for kind, col in zip(POS_KINDS, ("#999999", "#55a868", "#4a7bb7")):              # each kind
        a.plot(range(1, EPOCHS + 1), nets[kind][1], "o-", color=col, ms=3, label=f"positions: {kind}")  # trajectory
    a.set_xlabel("pass"); a.set_ylabel("accuracy on A"); a.legend(fontsize=8); a.set_title("3. Bag of patches: does 'where' help?", fontsize=10)  # axes and title
    a = ax[0, 3]                                                                      # panel 4: fixed scramble
    names = list(scr); xx = np.arange(len(names))                                     # the two models
    a.bar(xx - 0.2, [scr[n][0] for n in names], 0.4, color="#9aa9c8", label="ordinary digits")  # ordinary
    a.bar(xx + 0.2, [scr[n][1] for n in names], 0.4, color="#c44e52", label="one fixed scramble")  # scrambled
    lo = min(min(v[:2]) for v in scr.values()); a.set_ylim(max(0, lo - 0.05), 1.0)    # zoomed
    a.set_xticks(xx); a.set_xticklabels(names, fontsize=9); a.set_ylabel("accuracy on R"); a.legend(fontsize=8)  # axes and title
    a.set_title("4. Trained and tested on scrambled digits", fontsize=10)             # title
    S, So, Sf = sims; w = 28 // P; c = (w // 2) * w + w // 2                          # the centre position
    for a, M, t in ((ax[1, 0], S, "5. Learned positions: similarity to the centre"),  # panels 5-7
                    (ax[1, 1], So, "6. Learned on scrambled digits, put back"),           # panel 6
                    (ax[1, 2], Sf, "7. Fixed sine-cosine: similarity to the centre")):    # panel 7
        im = a.imshow(M[c].reshape(w, w), cmap="viridis"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10)  # one row as a grid
        fig.colorbar(im, ax=a, fraction=0.046)                                        # scale
    a = ax[1, 3]                                                                      # panel 8: patch size
    ps = list(sizes); a.plot(ps, [sizes[p][0] for p in ps], "o-", color="#4a7bb7")   # accuracy against patch side
    for p in ps:                                                                      # label each point with its token count
        a.annotate(f"{sizes[p][2]} tokens", (p, sizes[p][0]), textcoords="offset points", xytext=(4 if p < max(ps) else -52, -12), fontsize=8)  # how many tokens, beside each point
    a.set_xlabel("patch side (pixels)"); a.set_ylabel("accuracy on R"); a.set_xticks(ps); a.set_title("8. Patch size", fontsize=10)  # axes and title
    fig.suptitle("Day 197: an image as a sequence of patches, with and without positions", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "patch_embedding_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the first stage of a vision transformer
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.4); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.3, h=1.2):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.3, 2.2, "28 x 28 digit", "#e3f1dc", w=2.0)                                  # input
    box(4.0, 2.2, "cut into 49 patches\nof 4 x 4 (patchify)", "#dbe8f5")              # patches
    box(6.8, 2.2, "each patch x W:\n16 -> 64 numbers\n(PatchEmbed)", "#fff1cc")       # embedding
    box(9.6, 2.2, "+ a position vector\nfor each of the 49\n(learned or fixed)", "#f5dbdb")  # positions
    box(12.5, 2.2, "49 tokens of 64:\na sequence for\nattention (Day 198)", "#e8dff5", w=2.4)  # output
    arrow((2.3, 2.2), (2.85, 2.2)); arrow((5.15, 2.2), (5.65, 2.2)); arrow((7.95, 2.2), (8.45, 2.2)); arrow((10.75, 2.2), (11.3, 2.2))  # left to right
    ax.text(6.8, 3.4, "same weights for every patch = a 4 x 4 convolution with stride 4", ha="center", fontsize=9)  # the point of section 2
    ax.text(9.6, 0.95, "without it, the sequence is a bag: order is lost", ha="center", fontsize=9)  # the point of section 4
    ax.set_title("Day 197: the first stage of a vision transformer", fontsize=11)     # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "patch_embedding_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    X, y, XA, yA, XR, yR = setup()                                                    # the digits
    demo_tokens(X)                                                                    # section 1
    demo_conv(X)                                                                      # section 2
    nets = demo_positions(X, y, XA, yA, XR, yR)                                       # section 3
    perm, scr, Xs = demo_shuffle(X, y, XA, yA, XR, yR, nets)                          # section 4
    sims = demo_learned(nets, perm, scr)                                              # section 5
    sizes = demo_sizes(X, y, XA, yA, XR, yR, nets)                                    # section 6
    plot_results(X, Xs, nets, scr, sims, sizes); draw_diagram()                       # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
