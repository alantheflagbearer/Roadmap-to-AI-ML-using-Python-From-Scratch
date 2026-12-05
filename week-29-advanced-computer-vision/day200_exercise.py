"""
Day 200 Exercise -- SimCLR: Learning from Pictures Without Labels

The fifth of Week 29's parts for Day 202's build: contrastive
self-supervised pretraining in the style of SimCLR (Chen et al., 2020).
Two random views of the same digit should land close together, and far
from the views of every other digit in the batch. No labels are used.

    views(X, rng, area)             a random crop (resized back to 28 x 28), a change of ink strength, and noise
    nt_xent(Z, tau)                 the contrastive loss of 2B projections, its gradient, and how often the twin is nearest
    encoder(seed), proj_head(seed)  Day 196's CNN up to its 64 features; a small MLP on top (used only in pretraining)
    train_simclr(enc, head, X, epochs, lr, batch, tau, seed, watch, make)   Adam on both, 2B views per batch
    features(enc, X)                the encoder's 64 numbers per image
    linear_probe(Ftr, ytr, epochs, lr, seed)   a single Dense layer trained on frozen features
    knn_acc(Ftr, ytr, Fte, yte, k)  k nearest neighbours by cosine similarity, majority vote

Built on Day 196's CNN and Day 189's crop and training loop (Week 28).
Checked by hand: the loss's gradient against finite differences, the loss
of perfectly matched and of random projections, a crop that keeps the
whole picture, and a 1-nearest-neighbour vote.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Day 196 lives here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day196_exercise as d196                      # Day 196: digit_cnn; Day 189 inside
d189 = d196.d189                                        # Day 189's crop, predict, train
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged
Adam = d189.d126.Adam                                   # Day 126's Adam


def views(X, rng, area=(0.35, 1.0), ink=(0.6, 1.0), noise=0.1):  # one random view of each image in X
    out = np.empty_like(X); m = len(X)                                                # the views
    side = 28 * np.sqrt(rng.uniform(area[0], area[1], m))                             # a square covering 35-100% of the picture
    x0 = rng.uniform(0, 28 - side); y0 = rng.uniform(0, 28 - side)                    # where it starts (inside the picture)
    for i in range(m):                                                                # each image
        out[i, 0] = d189.crop(X[i, 0], x0[i], y0[i], side[i])                         # cut out and resized back to 28 x 28
    out *= rng.uniform(ink[0], ink[1], (m, 1, 1, 1)).astype(X.dtype)                  # fainter or stronger ink
    out += (noise * rng.randn(*out.shape)).astype(X.dtype)                            # a little noise
    return np.clip(out, 0, 1)                                                         # kept in [0, 1]


def nt_xent(Z, tau):                                    # contrastive loss of 2B rows: row i's twin is row i +- B
    n = len(Z); B = n // 2                                                            # all views; pairs
    nrm = np.linalg.norm(Z, axis=1, keepdims=True); U = Z / nrm                       # unit vectors
    S = U @ U.T / tau; np.fill_diagonal(S, -np.inf)                                   # cosine similarities over tau; never compare a view with itself
    twin = np.r_[np.arange(B, n), np.arange(B)]                                       # each row's twin
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)            # softmax over the other 2B - 1 views
    loss = -np.log(P[np.arange(n), twin] + 1e-12).mean()                              # cross-entropy: 'which one is my twin?'
    G = P.copy(); G[np.arange(n), twin] -= 1; G /= n * tau                            # d loss / d (u_i . u_j), row by row
    dU = G @ U + G.T @ U                                                              # each u_i appears in row i and in column i
    dZ = (dU - U * (U * dU).sum(1, keepdims=True)) / nrm                              # through the normalisation
    top1 = float((S.argmax(1) == twin).mean())                                        # how often the twin is the nearest view
    return float(loss), dZ, top1                                                      # loss, gradient, twin-is-nearest share


def encoder(seed):                                      # Day 196's CNN without its last layer: 28 x 28 -> 64 features
    return Net(d196.digit_cnn(seed).layers[:7])                                       # the same weights as digit_cnn(seed) for those layers


def proj_head(seed, d=64, k=32):                        # SimCLR's projection head: 64 -> 64 -> ReLU -> 32
    r = np.random.RandomState(seed + 100)                                             # its own weights
    return Net([Dense(d, d, r), Act("relu"), Dense(d, k, r)])                        # two dense layers


def train_simclr(enc, head, X, epochs, lr, batch, tau, seed, watch=None, make=None):  # pretrain without labels
    opt = Adam(enc.net + head.net, lr); rng = np.random.RandomState(seed)             # one Adam for both networks
    ra = np.random.RandomState(seed + 1000); hist = []                                # view draws; per-pass results
    make = make or views                                                              # how a view is made (views unless told otherwise)
    for _ in range(epochs):                                                           # passes over the images
        o = rng.permutation(len(X)); losses, tops = [], []                            # a new order; this pass's numbers
        for s in range(0, len(X) - batch + 1, batch):                                 # full batches only
            xb = X[o[s:s + batch]]; V = np.concatenate([make(xb, ra), make(xb, ra)])    # two views of each image
            Z = head.forward(enc.forward(V)); loss, dZ, top = nt_xent(Z, tau)         # forward and the loss
            gh, dF = head.backward(dZ); ge, _ = enc.backward(dF)                      # backward through both
            opt.step(enc.net + head.net, ge + gh); losses.append(loss); tops.append(top)  # one step; kept
        hist.append(dict(loss=float(np.mean(losses)), top1=float(np.mean(tops)), watch=watch(enc) if watch else None))  # the pass
    return hist                                                                       # one entry per pass


def features(enc, X):                                   # the encoder's 64 numbers per image
    return d189.predict(enc, X)                                                       # in batches


def linear_probe(Ftr, ytr, epochs=100, lr=1e-2, seed=0):  # one Dense layer on frozen features (standardised)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6                                           # standardise with the training features
    net = Net([Dense(Ftr.shape[1], 10, np.random.RandomState(seed))])                 # 64 -> 10
    d189.train(net, (Ftr - mu) / sd, lambda out, idx: d189.ce(out, ytr[idx]), epochs, lr, 256, seed)  # Day 189's loop
    return lambda F: d189.predict(net, (F - mu) / sd).argmax(1)                       # a classifier for new features


def knn_acc(Ftr, ytr, Fte, yte, k=20):                  # cosine k-nearest neighbours, majority vote
    A = Ftr / (np.linalg.norm(Ftr, axis=1, keepdims=True) + 1e-12)                    # unit vectors
    Bm = Fte / (np.linalg.norm(Fte, axis=1, keepdims=True) + 1e-12)                   # unit vectors
    pred = []                                                                         # one answer per test image
    for s in range(0, len(Bm), 1000):                                                 # in chunks, to keep memory small
        nn = np.argsort(-(Bm[s:s + 1000] @ A.T), 1)[:, :k]                            # the k most similar training images
        pred.extend(np.bincount(row, minlength=10).argmax() for row in ytr[nn])       # the most common digit among them
    return float((np.array(pred) == yte).mean())                                      # share right


def hand_check():                                       # small cases worked out on paper
    r = np.random.RandomState(0); Z = r.randn(6, 4)                                   # 3 pairs of 4-number projections
    _, g, _ = nt_xent(Z, 0.5); num = np.zeros_like(Z)                                 # analytic gradient; numerical copy
    for i in np.ndindex(Z.shape):                                                     # every entry
        a = Z.copy(); a[i] += 1e-6; b = Z.copy(); b[i] -= 1e-6                        # nudged
        num[i] = (nt_xent(a, 0.5)[0] - nt_xent(b, 0.5)[0]) / 2e-6                     # slope
    print(f"NT-Xent gradient against finite differences: largest gap {np.abs(g - num).max():.1e} (should be tiny)")
    E = np.eye(4)[:2]; L1, _, t1 = nt_xent(np.concatenate([E, E]), 0.1)               # 2 pairs; each view identical to its twin, orthogonal to the other pair
    print(f"perfect pairs, tau 0.1: loss {L1:.4f}, twin nearest {t1:.2f} (by hand -log(e^10 / (e^10 + 2 e^0)) = {-np.log(np.exp(10) / (np.exp(10) + 2)):.4f}, 1.00)")
    L0, _, _ = nt_xent(np.ones((8, 3)), 0.5)                                          # every view the same: no way to tell twins apart
    print(f"all projections equal, 8 views: loss {L0:.4f} (by hand log 7 = {np.log(7):.4f})")
    X = r.rand(1, 1, 28, 28).astype(np.float32)                                       # one image
    V = views(X, r, area=(1.0, 1.0), ink=(1.0, 1.0), noise=0.0)                       # a 'crop' of the whole picture, nothing else changed
    print(f"a view covering the whole picture, no ink change, no noise: largest change {np.abs(V - X).max():.1e} (by hand 0)")
    Ft = np.array([[1.0, 0], [0, 1.0]]); yt = np.array([3, 7])                        # two stored examples
    print(f"1-nearest neighbour of [0.9, 0.1] and [0.2, 0.8]: accuracy {knn_acc(Ft, yt, np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([3, 7]), k=1):.2f} (by hand 1.00)")


if __name__ == "__main__":  # the hand checks
    hand_check()                                                                      # print them
